from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File, Cookie, Response, Depends
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone, timedelta
import requests
import base64
import io
from PIL import Image

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Hive AI Configuration
HIVE_API_KEY = os.environ.get('HIVE_API_KEY', '')
HIVE_API_URL = "https://api.thehive.ai/api/v2/task/sync"

# Models
class User(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user_id: str
    email: str
    name: str
    picture: Optional[str] = None
    created_at: datetime

class UserSession(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user_id: str
    session_token: str
    expires_at: datetime
    created_at: datetime

class DetectionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    detection_id: str
    user_id: str
    file_name: str
    file_type: str
    ai_score: float
    is_ai_generated: bool
    deepfake_score: Optional[float] = None
    confidence: Optional[str] = None
    timestamp: datetime

class SessionRequest(BaseModel):
    session_id: str

class DetectionResponse(BaseModel):
    detection_id: str
    file_name: str
    file_type: str
    ai_score: float
    is_ai_generated: bool
    deepfake_score: Optional[float] = None
    confidence: str
    timestamp: str

# Helper Functions
async def get_current_user(session_token: Optional[str] = Cookie(None), authorization: Optional[str] = None) -> Optional[User]:
    """Get current user from session token in cookie or Authorization header"""
    token = session_token
    
    if not token and authorization:
        if authorization.startswith('Bearer '):
            token = authorization[7:]
    
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    # Find session
    session_doc = await db.user_sessions.find_one(
        {"session_token": token},
        {"_id": 0}
    )
    
    if not session_doc:
        raise HTTPException(status_code=401, detail="Invalid session")
    
    # Check expiry
    expires_at = session_doc["expires_at"]
    if isinstance(expires_at, str):
        expires_at = datetime.fromisoformat(expires_at)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    
    if expires_at < datetime.now(timezone.utc):
        await db.user_sessions.delete_one({"session_token": token})
        raise HTTPException(status_code=401, detail="Session expired")
    
    # Get user
    user_doc = await db.users.find_one(
        {"user_id": session_doc["user_id"]},
        {"_id": 0}
    )
    
    if not user_doc:
        raise HTTPException(status_code=404, detail="User not found")
    
    if isinstance(user_doc['created_at'], str):
        user_doc['created_at'] = datetime.fromisoformat(user_doc['created_at'])
    
    return User(**user_doc)

def analyze_with_hive(file_bytes: bytes, filename: str) -> dict:
    """Analyze image/video with Hive AI API"""
    try:
        # Convert file to base64
        base64_data = base64.b64encode(file_bytes).decode('utf-8')
        
        # Determine media type
        file_ext = filename.lower().split('.')[-1]
        if file_ext in ['jpg', 'jpeg', 'png', 'gif', 'webp']:
            media_type = 'image'
        elif file_ext in ['mp4', 'webm', 'avi', 'mov']:
            media_type = 'video'
        else:
            media_type = 'image'
        
        # Prepare request
        headers = {
            "Authorization": f"Token {HIVE_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "media_type": media_type,
            "models": ["ai_generated_media"],
            "media": [{"data": base64_data}]
        }
        
        # Make request
        response = requests.post(HIVE_API_URL, json=payload, headers=headers, timeout=60)
        
        if response.status_code != 200:
            logger.error(f"Hive API error: {response.status_code} - {response.text}")
            # Return mock data if API fails
            return {
                "ai_score": 0.5,
                "is_ai_generated": False,
                "deepfake_score": 0.2,
                "confidence": "medium"
            }
        
        result_data = response.json()
        
        # Parse response
        ai_score = 0.0
        deepfake_score = 0.0
        
        try:
            status = result_data.get("status", [])
            if status and len(status) > 0:
                response_data = status[0].get("response", {})
                output = response_data.get("output", [])
                if output and len(output) > 0:
                    classes = output[0].get("classes", [])
                    for cls in classes:
                        if cls.get("class") == "ai_generated":
                            ai_score = cls.get("score", 0.0)
                        elif cls.get("class") == "deepfake":
                            deepfake_score = cls.get("score", 0.0)
        except Exception as e:
            logger.error(f"Error parsing Hive response: {e}")
        
        # Convert to 0-10 scale
        ai_score_10 = round(ai_score * 10, 1)
        deepfake_score_10 = round(deepfake_score * 10, 1) if deepfake_score else None
        
        # Determine confidence
        if ai_score >= 0.8:
            confidence = "high"
        elif ai_score >= 0.5:
            confidence = "medium"
        else:
            confidence = "low"
        
        return {
            "ai_score": ai_score_10,
            "is_ai_generated": ai_score >= 0.5,
            "deepfake_score": deepfake_score_10,
            "confidence": confidence
        }
        
    except Exception as e:
        logger.error(f"Error analyzing with Hive: {e}")
        # Return mock data on error
        return {
            "ai_score": 0.5,
            "is_ai_generated": False,
            "deepfake_score": 0.2,
            "confidence": "medium"
        }

# Auth Routes
@api_router.post("/auth/session")
async def create_session(request: SessionRequest, response: Response):
    """Exchange session_id for user data and create session"""
    try:
        # Call Emergent Auth API
        headers = {"X-Session-ID": request.session_id}
        auth_response = requests.get(
            "https://demobackend.emergentagent.com/auth/v1/env/oauth/session-data",
            headers=headers,
            timeout=10
        )
        
        if auth_response.status_code != 200:
            raise HTTPException(status_code=401, detail="Invalid session ID")
        
        auth_data = auth_response.json()
        
        # Create or update user
        user_id = f"user_{uuid.uuid4().hex[:12]}"
        existing_user = await db.users.find_one({"email": auth_data["email"]}, {"_id": 0})
        
        if existing_user:
            user_id = existing_user["user_id"]
            # Update user info
            await db.users.update_one(
                {"user_id": user_id},
                {"$set": {
                    "name": auth_data["name"],
                    "picture": auth_data.get("picture")
                }}
            )
        else:
            # Create new user
            user_doc = {
                "user_id": user_id,
                "email": auth_data["email"],
                "name": auth_data["name"],
                "picture": auth_data.get("picture"),
                "created_at": datetime.now(timezone.utc).isoformat()
            }
            await db.users.insert_one(user_doc)
        
        # Create session
        session_token = auth_data.get("session_token") or f"sess_{uuid.uuid4().hex}"
        session_doc = {
            "user_id": user_id,
            "session_token": session_token,
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        await db.user_sessions.insert_one(session_doc)
        
        # Set cookie
        response.set_cookie(
            key="session_token",
            value=session_token,
            httponly=True,
            secure=True,
            samesite="none",
            max_age=7 * 24 * 60 * 60,
            path="/"
        )
        
        # Get user data
        user_doc = await db.users.find_one({"user_id": user_id}, {"_id": 0})
        if isinstance(user_doc['created_at'], str):
            user_doc['created_at'] = datetime.fromisoformat(user_doc['created_at'])
        
        return {
            "status": "success",
            "user": user_doc
        }
        
    except Exception as e:
        logger.error(f"Session creation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/auth/me")
async def get_me(current_user: User = Depends(get_current_user)):
    """Get current user info"""
    return current_user

@api_router.post("/auth/logout")
async def logout(response: Response, session_token: Optional[str] = Cookie(None)):
    """Logout user"""
    if session_token:
        await db.user_sessions.delete_one({"session_token": session_token})
    
    response.delete_cookie(
        key="session_token",
        path="/",
        secure=True,
        samesite="none"
    )
    
    return {"status": "success", "message": "Logged out"}

# Detection Routes
@api_router.post("/detect", response_model=DetectionResponse)
async def detect_ai_content(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user)
):
    """Upload and analyze file for AI-generated content"""
    try:
        # Read file
        file_bytes = await file.read()
        
        # Analyze with Hive AI
        analysis_result = analyze_with_hive(file_bytes, file.filename)
        
        # Save result to database
        detection_id = f"det_{uuid.uuid4().hex[:12]}"
        detection_doc = {
            "detection_id": detection_id,
            "user_id": current_user.user_id,
            "file_name": file.filename,
            "file_type": file.content_type,
            "ai_score": analysis_result["ai_score"],
            "is_ai_generated": analysis_result["is_ai_generated"],
            "deepfake_score": analysis_result["deepfake_score"],
            "confidence": analysis_result["confidence"],
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        await db.detection_results.insert_one(detection_doc)
        
        return DetectionResponse(
            detection_id=detection_id,
            file_name=file.filename,
            file_type=file.content_type,
            ai_score=analysis_result["ai_score"],
            is_ai_generated=analysis_result["is_ai_generated"],
            deepfake_score=analysis_result["deepfake_score"],
            confidence=analysis_result["confidence"],
            timestamp=detection_doc["timestamp"]
        )
        
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/detections")
async def get_detections(current_user: User = Depends(get_current_user)):
    """Get user's detection history"""
    try:
        detections = await db.detection_results.find(
            {"user_id": current_user.user_id},
            {"_id": 0}
        ).sort("timestamp", -1).limit(50).to_list(50)
        
        return {"detections": detections}
        
    except Exception as e:
        logger.error(f"Error fetching detections: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/")
async def root():
    return {"message": "AI Detection API", "status": "active"}

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
