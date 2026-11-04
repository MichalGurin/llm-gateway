"""Authentication dependency for protected gateway endpoints."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.gateway.service import GatewayService

bearer_scheme = HTTPBearer(auto_error=False)


async def require_api_key(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    """Validate the configured bearer key and return its stable principal ID."""
    service: GatewayService = request.app.state.gateway
    if not service.settings.GATEWAY_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="gateway authentication is not configured",
        )
    supplied_key = credentials.credentials if credentials and credentials.scheme.lower() == "bearer" else None
    principal_id = service.authenticate_api_key(supplied_key)
    if principal_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal_id
