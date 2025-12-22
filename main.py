import os
import base64
import json
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from openai import OpenAI

# ----------------------------
# App setup
# ----------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MAX_IMAGES = 10


# ----------------------------
# Vision: Ingredient extraction
# ----------------------------

def extract_ingredients_with_openai(image_bytes: bytes) -> List[str]:
    """
    Uses GPT-4o Vision to extract food ingredients from an image.
    Returns a clean list of ingredient names.
    """
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract food ingredients from fridge or pantry images. "
                    "Return ONLY valid JSON in this exact format:\n"
                    '{ "ingredients": ["eggs", "milk", "strawberries"] }'
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "List all visible food ingredients."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        },
                    },
                ],
            },
        ],
        max_tokens=300,
    )

    text = response.choices[0].message.content.strip()

    try:
        data = json.loads(text)
        ingredients = data.get("ingredients", [])
        if isinstance(ingredients, list):
            return [str(x).lower().strip() for x in ingredients if str(x).strip()]
    except Exception:
        pass

    return []


# ----------------------------
# Text: Recipe generation
# ----------------------------

def generate_recipes(ingredients: List[str], diet: str, time: str, servings: int):
    ingredients_text = ", ".join(ingredients)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a recipe generator. "
                    "You MUST return ONLY valid JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Create EXACTLY 3 recipes using mainly these ingredients:\n"
                    f"{ingredients_text}\n\n"
                    f"Diet: {diet}\n"
                    f"Time: {time}\n"
                    f"Servings: {servings}\n\n"
                    "Return ONLY valid JSON in this format:\n"
                    "{\n"
                    '  "recipes": [\n'
                    "    {\n"
                    '      "title": "string",\n'
                    '      "description": "string",\n'
                    '      "time": "string",\n'
                    '      "calories": 0,\n'
                    '      "servings": 1,\n'
                    '      "ingredients": ["string"],\n'
                    '      "steps": ["string"]\n'
                    "    }\n"
                    "  ]\n"
                    "}"
                ),
            },
        ],
        max_tokens=800,
    )

    text = response.choices[0].message.content.strip()

    try:
        data = json.loads(text)
        return data.get("recipes", [])
    except Exception:
        return []


# ----------------------------
# API endpoint
# ----------------------------

@app.post("/generate-recipes/")
async def generate_recipes_endpoint(
    files: List[UploadFile] = File(...),
    diet: str = Form("any"),
    time: str = Form("30 minutes"),
    servings: int = Form(1),
):
    try:
        if not files:
            return JSONResponse(
                status_code=400,
                content={"error": "No images uploaded."},
            )

        files = files[:MAX_IMAGES]

        all_ingredients = []

        # Extract ingredients per image
        for file in files:
            image_bytes = await file.read()
            ingredients = extract_ingredients_with_openai(image_bytes)

            for item in ingredients:
                if item not in all_ingredients:
                    all_ingredients.append(item)

        if not all_ingredients:
            return {
                "ingredients_detected": [],
                "recipes": [],
                "image_count": len(files),
                "message": "No ingredients detected. Try clearer images.",
            }

        recipes = generate_recipes(all_ingredients, diet, time, servings)

        return {
            "ingredients_detected": all_ingredients,
            "recipes": recipes,
            "image_count": len(files),
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )
