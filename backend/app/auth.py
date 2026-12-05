import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

load_dotenv()
root_dir = Path(__file__).resolve().parents[2]

JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-me")
JWT_ALGORITHM = "HS256"
USERS_PATH = root_dir / "veridian_legal_dataset" / "users_seed.json"

with open(USERS_PATH, "r", encoding="utf-8") as f:
    USERS_DB: dict[str, dict] = {u["username"]: u for u in json.load(f)}

security = HTTPBearer()

def authenticate_user(username: str, password: str) -> dict:
    user = USERS_DB.get(username)
    if not user or user["password"] != password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    return user

def create_access_token(user: dict) -> str:
    payload = {
        "sub": user["username"],
        "display_name": user.get("display_name", user["username"]),
        "role": user["role"],
        "matters": user["matters"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=12),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def get_current_user(
        credentials: HTTPAuthorizationCredentials = Depends(security),
) -> dict:
    token = credentials.credentials
    try:
        payload= jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {
            "username": payload["sub"],
            "display_name": payload.get("display_name", payload["sub"]),
            "role": payload["role"],
            "matters": payload["matters"],
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid session token")