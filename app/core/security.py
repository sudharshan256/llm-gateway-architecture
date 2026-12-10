
import secrets

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPBasic, HTTPBasicCredentials

from app.core.config import settings


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)

dashboard_basic = HTTPBasic(auto_error=False)


async def verify_api_key(
    api_key: str | None = Security(api_key_header),
):
    configured_key = settings.GATEWAY_API_KEY

    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway API authentication is not configured.",
        )

    if (
        not api_key
        or not secrets.compare_digest(api_key, configured_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )

    return api_key


async def verify_dashboard_access(
    credentials: HTTPBasicCredentials | None = Depends(dashboard_basic),
):
    username = settings.DASHBOARD_USERNAME
    password = settings.DASHBOARD_PASSWORD
    DASHBOARD_USERNAME: str | None = None
    DASHBOARD_PASSWORD: str | None = None

    if not username or not password:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dashboard credentials are not configured.",
        )

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Dashboard authentication required.",
            headers={"WWW-Authenticate": "Basic"},
        )

    username_valid = secrets.compare_digest(
        credentials.username,
        username,
    )

    password_valid = secrets.compare_digest(
        credentials.password,
        password,
    )

    if not (username_valid and password_valid):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect dashboard credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username
