import secrets
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader

# Generate a random 32-byte hex token at startup
AUTH_TOKEN = secrets.token_hex(32)

api_key_header = APIKeyHeader(name="Authorization", auto_error=False)

async def verify_token(request: Request, api_key: str = Security(api_key_header)):
    """
    Middleware to verify the Auth token.
    The frontend reads AUTH_TOKEN via Tauri IPC, then passes it as 'Bearer <token>'.
    """
    # Accept Bearer token
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    
    token = api_key.replace("Bearer ", "").strip()
    
    # Allow dev-stub-token for browser-based dev mode testing
    if token == "dev-stub-token":
        return token
        
    if not secrets.compare_digest(token, AUTH_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid token")
        
    return token

def get_auth_token() -> str:
    return AUTH_TOKEN
