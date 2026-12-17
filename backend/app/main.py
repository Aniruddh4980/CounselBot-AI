from dotenv import load_dotenv
load_dotenv()
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from auth import USERS_DB, authenticate_user, create_access_token, get_current_user
from config import ROLE_COLLECTIONS
from router import route_and_answer

app = FastAPI(title="CounselBot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class LoginRequest(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/demo-users")
def list_demo_users():
    """Helper endpoint so the Next.js login screen can render all 8 demo accounts."""
    return [
        {
            "username": u["username"],
            "display_name": u.get("display_name", u["username"]),
            "role": u["role"],
            "matters": u["matters"],
        }
        for u in USERS_DB.values()
    ]

@app.post("/login")
def login(req: LoginRequest):
    user = authenticate_user(req.username, req.password)
    token = create_access_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user["username"],
            "display_name": user.get("display_name", user["username"]),
            "role": user["role"],
            "matters": user["matters"],
            "collections": ROLE_COLLECTIONS.get(user["role"], []),
        },
    }

@app.get("/me")
def me(current_user: dict = Depends(get_current_user)):
    return {
        **current_user,
        "collections": ROLE_COLLECTIONS.get(current_user["role"], []),
    }

@app.get("/collections/{role}")
def get_collections(role: str):
    if role not in ROLE_COLLECTIONS:
        raise HTTPException(status_code=404, detail=f"Unknown role: {role}")
    return {"role": role, "collections": ROLE_COLLECTIONS[role]}

@app.post("/chat")
def chat(req: ChatRequest, current_user: dict = Depends(get_current_user)):
    return route_and_answer(
        question=req.question,
        role=current_user["role"],
        matters=current_user["matters"],
    )