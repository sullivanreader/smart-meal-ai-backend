import base64
import json
import re
from typing import List, Dict, Any

import requests
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://127.0.0.1:11434"

# Use your working vision model here
VISION_MODEL = "llama3.2-vision"

# Use a text model for recipes (can also be llama3.2-vision if you want)
RECIPE_MODEL = "llama3.2"

MAX_IMAGES = 10

VISION_TIMEOUT = 90   # per image
RECIPE_TIMEOUT = 120   # recipe generation


def call_ollama_chat(model: str, messages: List[dict], timeout: int) -> str:
    payload = {"model": model, "messages": messages, "stream": False}
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "")


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Tries hard to extract a JSON object from model output.
    Works even if the model wraps it in extra text or markdown.
    """
    if not text:
        return {}

    # 1) If it's pure JSON already
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2) Try to find first {...} JSON object block
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    return {}


def extract_ingredients_from_image(img_b64: str) -> List[str]:
    """
    Vision model called on ONE image at a time.
    Returns a cleaned list of ingredients (lowercase, unique).
    Never crashes.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You extract food ingredients from fridge/pantry photos.\n"
                "Return ONLY valid JSON exactly like:\n"
                '{ "ingredients": ["eggs", "milk", "strawberries"] }'
            ),
        },
        {
            "role": "user",
            "content": (
                "List all visible FOOD ingredients. "
                "Do NOT include brands, containers, packaging, or non-food items. "
                "Return ONLY valid JSON."
            ),
            "images": [img_b64],
        },
    ]

    text = ""
    try:
        text = call_ollama_chat(VISION_MODEL, messages, timeout=VISION_TIMEOUT)
        obj = extract_json_object(text)
        ingredients = obj.get("ingredients", [])
        if not isinstance(ingredients, list):
            ingredients = []
    except Exception:
        ingredients = []

    cleaned: List[str] = []
    for item in ingredients:
        if isinstance(item, str):
            val = item.strip().lower()
            if val and val not in cleaned:
                cleaned.append(val)

    return cleaned


def generate_recipes_json(ingredients: List[str], diet: str, time: str, servings: int) -> Dict[str, Any]:
    """
    Calls text model to generate STRICT JSON for 3 recipes.
    """
    ingredients_text = ", ".join(ingredients)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a recipe generator. "
                "You MUST return ONLY valid JSON and nothing else."
            ),
        },
        {
            "role": "user",
            "content": (
                "Create EXACTLY 3 recipes using mainly these ingredients:\n"
                f"{ingredients_text}\n\n"
                f"Diet: {diet}\nTime: {time}\nServings: {servings}\n\n"
                "Return ONLY valid JSON in EXACTLY this format:\n"
                "{\n"
                '  "recipes": [\n'
                "    {\n"
                '      "title": "string",\n'
                '      "description": "string",\n'
                '      "time": "string (e.g. 20 minutes)",\n'
                '      "calories": 0,\n'
                '      "servings": 1,\n'
                '      "ingredients": ["string", "string"],\n'
                '      "steps": ["string", "string"]\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                "Rules:\n"
                "- recipes array MUST have 3 items\n"
                "- calories MUST be a number\n"
                "- ingredients MUST be a list of strings\n"
                "- steps MUST be a list of strings\n"
                "- include metric + imperial inside ingredient strings where possible\n"
            ),
        },
    ]

    text = call_ollama_chat(RECIPE_MODEL, messages, timeout=RECIPE_TIMEOUT)
    obj = extract_json_object(text)

    # Validate & force shape
    recipes = obj.get("recipes", [])
    if not isinstance(recipes, list):
        recipes = []

    cleaned_recipes = []
    for r in recipes[:3]:
        if not isinstance(r, dict):
            continue
        cleaned_recipes.append({
            "title": str(r.get("title", "Untitled Recipe")),
            "description": str(r.get("description", "")),
            "time": str(r.get("time", "")),
            "calories": int(r.get("calories", 0)) if str(r.get("calories", "0")).isdigit() else 0,
            "servings": int(r.get("servings", servings)) if str(r.get("servings", servings)).isdigit() else servings,
            "ingredients": r.get("ingredients", []) if isinstance(r.get("ingredients", []), list) else [],
            "steps": r.get("steps", []) if isinstance(r.get("steps", []), list) else [],
        })

    # If model returned less than 3, pad safely
    while len(cleaned_recipes) < 3:
        cleaned_recipes.append({
            "title": "Recipe idea",
            "description": "Could not generate full recipe details. Try again.",
            "time": time,
            "calories": 0,
            "servings": servings,
            "ingredients": [],
            "steps": [],
        })

    return {"recipes": cleaned_recipes}


@app.post("/generate-recipes/")
async def generate_recipes(
    files: List[UploadFile] = File(...),
    diet: str = Form("any"),
    time: str = Form("30 minutes"),
    servings: int = Form(1),
):
    try:
        if not files:
            return JSONResponse(status_code=400, content={"error": "No images uploaded."})

        if len(files) > MAX_IMAGES:
            files = files[:MAX_IMAGES]

        all_ingredients: List[str] = []
        per_image: List[List[str]] = []

        # 1) Extract ingredients per image (safe)
        for f in files:
            img_bytes = await f.read()
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")

            ing = extract_ingredients_from_image(img_b64)
            per_image.append(ing)
            for item in ing:
                if item not in all_ingredients:
                    all_ingredients.append(item)

        # If nothing detected, return useful response
        if not all_ingredients:
            return {
                "ingredients_detected": [],
                "per_image_ingredients": per_image,
                "recipes": [],
                "image_count": len(files),
                "message": "No ingredients detected. Try clearer photos or fewer images.",
            }

        # 2) Generate structured recipe JSON
        recipes_obj = generate_recipes_json(all_ingredients, diet, time, servings)

        return {
            "ingredients_detected": all_ingredients,
            "per_image_ingredients": per_image,
            "recipes": recipes_obj["recipes"],
            "image_count": len(files),
        }

    except requests.exceptions.ConnectionError:
        return JSONResponse(status_code=500, content={"error": "Cannot reach Ollama at 127.0.0.1:11434"})
    except requests.exceptions.Timeout:
        return JSONResponse(status_code=500, content={"error": "Ollama request timed out. Try fewer images."})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
