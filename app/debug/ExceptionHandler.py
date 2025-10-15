import logging
import sys
import grpc
from functools import wraps
from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException
from app.domain.exceptions.authorization.UnauthorizedException import UnauthorizedException
from app.domain.exceptions.validation.ValidationException import ValidationException

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

logger = logging.getLogger("[ExceptionLogger]")

def exception_handler(func):
    @wraps(func)
    async def wrapper(self, request, context):
        try:
            return await func(self, request, context)
        except UnauthorizedException as e:
            logger.warning(f"Unauthorized exception when trying to execute {func.__name__}")
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, f"{str(e)}")
        except ValidationException as e:
            logger.warning(f"Validation exception in {func.__name__}: {str(e)}")
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{e}; Validation error code: {e.code}")
        except BusinessException as e:
            logger.warning(f"Business exception in {func.__name__}: {str(e)}")
            await context.abort(_business_error_code_to_grpc(e.code), f"{e}; Business error code: {e.code}")
        #TODO: use different exceptions for user related ValueError's and internal value error
        except ValueError as e:
            logger.warning(f"Encountered invalid value: {str(e)}")
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{str(e)}")
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.UNAVAILABLE:
                error_message = "Unable to connect to T-invest client. Check your network connection and try again."
                logger.warning(error_message)
                await context.abort(grpc.StatusCode.UNAVAILABLE, error_message)
            logger.error(
                f"RPC Error in {func.__name__}: {str(e)}",
                exc_info=True
            )
            raise
        except Exception as e:
            logger.error(
                f"Unexpected error in {func.__name__}",
                exc_info=True
            )
            await context.abort(
                grpc.StatusCode.INTERNAL,
                f"Internal server error: {str(e)}"
            )
    return wrapper

def invest_api_exception_enricher(func):
    @wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except grpc.aio.AioRpcError as e:
            error_description = e.trailing_metadata().get('message')
            if error_description is not None:
                e.add_note(f"Failure reason: {error_description}")
            raise

    return wrapper


def _business_error_code_to_grpc(code: BusinessErrorCode):
    match code:
        case BusinessErrorCode.Unknown:                             return grpc.StatusCode.UNKNOWN
        case BusinessErrorCode.ModelNotFound:                       return grpc.StatusCode.NOT_FOUND
        case BusinessErrorCode.ExecutionNotFound:                   return grpc.StatusCode.NOT_FOUND
        case BusinessErrorCode.UserNotFound:                        return grpc.StatusCode.NOT_FOUND
        case BusinessErrorCode.BacktestNotFound:                    return grpc.StatusCode.NOT_FOUND
        case BusinessErrorCode.InvalidExecutionStateTransition:     return grpc.StatusCode.INVALID_ARGUMENT
        case BusinessErrorCode.InvalidBacktestStateTransition:      return grpc.StatusCode.INVALID_ARGUMENT
        case BusinessErrorCode.InvalidGridSearchStateTransition:    return grpc.StatusCode.INVALID_ARGUMENT
        case BusinessErrorCode.BacktestAlreadyQueued:               return grpc.StatusCode.INVALID_ARGUMENT
        case BusinessErrorCode.InvestApiKeyNotSet:                  return grpc.StatusCode.PERMISSION_DENIED
        case BusinessErrorCode.AccountAlreadyExists:                return grpc.StatusCode.ALREADY_EXISTS
        case BusinessErrorCode.AmbiguousInstrument:                 return grpc.StatusCode.FAILED_PRECONDITION
        case BusinessErrorCode.InvestAccountNotFound:               return grpc.StatusCode.NOT_FOUND
        case BusinessErrorCode.IncompletePortfolio:                 return grpc.StatusCode.FAILED_PRECONDITION
        case BusinessErrorCode.ModelKindResolveFailed:              return grpc.StatusCode.FAILED_PRECONDITION
        case BusinessErrorCode.TrainingSessionNotFound:             return grpc.StatusCode.NOT_FOUND
    return grpc.StatusCode.UNKNOWN
