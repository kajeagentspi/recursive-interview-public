#!/bin/bash

# FitFlow Workout Generation Test Script
TOKEN="ca75e0da253e5e56c615610083abbd8f280d835c0568fafbe63df52b1e2e6b0f"
BASE_URL="http://localhost:8000/v1/fitflow/generate"

echo "=== Test 1: Successful Generation (Chest with Dumbbells) ==="
curl -s -X POST "$BASE_URL" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_list": ["dumbbells"],
    "focus_area_id": "chest"
  }' | jq .status

echo -e "\n=== Test 2: Successful Generation (Core, Bodyweight only) ==="
curl -s -X POST "$BASE_URL" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_list": [],
    "focus_area_id": "core"
  }' | jq .status

echo -e "\n=== Test 3: Invalid Input (Focus Area) -> 422 Unprocessable Entity ==="
curl -s -o /dev/null -w "%{http_code}\n" -X POST "$BASE_URL" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_list": ["dumbbells"],
    "focus_area_id": "invalid_focus"
  }'

echo -e "\n=== Test 4: No matching exercises -> 400 Bad Request ==="
# Asking for chest exercises but only providing a pull-up bar (which is for back)
curl -s -o /dev/null -w "%{http_code}\n" -X POST "$BASE_URL" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_list": ["pull-up bar"],
    "focus_area_id": "chest"
  }'

echo -e "\n=== Test 5: Invalid Token -> 401 Unauthorized ==="
curl -s -o /dev/null -w "%{http_code}\n" -X POST "$BASE_URL" \
  -H "Authorization: Bearer invalid_token" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_list": ["bodyweight"],
    "focus_area_id": "legs"
  }'
