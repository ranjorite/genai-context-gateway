"""JWT / OAuth 2.0 Bearer authentication with ABAC/RBAC claims for the Context Gateway."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from genai_platform.config import get_settings

bearer_scheme = HTTPBearer(auto_error=True)

# Demo client directory with ABAC state policies; replace with Cognito/Entra ID in cloud
DEMO_CLIENTS: dict[str, dict[str, Any]] = {
    "reference-agent": {
        "secret": "local-agent-secret",
        "scopes": ["context:read", "context:sql"],
        "allowed_states": ["*"],
    },
    "admin-cli": {
        "secret": "local-admin-secret",
        "scopes": ["context:read", "context:write", "context:sql"],
        "allowed_states": ["*"],
    },
    "co-analyst": {
        "secret": "co-analyst-secret",
        "scopes": ["context:read", "context:sql"],
        "allowed_states": ["CO"],
    },
}


def create_access_token(
    subject: str,
    scopes: list[str] | None = None,
    allowed_states: list[str] | None = None,
) -> str:
    """Issue a signed JWT access token carrying RBAC scopes and ABAC state claims."""
    cfg = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "scopes": scopes or ["context:read", "context:write"],
        "allowed_states": allowed_states or ["*"],
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=cfg.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)


def verify_access_token(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict[str, Any]:
    """Validate incoming Bearer JWT and return claims."""
    cfg = get_settings()
    try:
        claims = jwt.decode(
            credentials.credentials,
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
        )
        return claims
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc
