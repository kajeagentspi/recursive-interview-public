import json
import logging
import os
from typing import List, Dict, Any, Optional
from backend.schemas import Exercise, WorkoutItem, FitFlowGenerateRequest, AIWorkoutItemSuggestion

logger = logging.getLogger("workout_backend")

def generate_workout_with_llm(
    client: Any,
    model: str,
    request: FitFlowGenerateRequest,
    available_exercises: List[Exercise],
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Calls the LLM to generate a workout based on strict constraints.
    Has a retry mechanism if initial validation fails.
    """
    
    # Prepare exercise library for the prompt
    exercise_lib = [
        {
            "id": e.id,
            "name": e.name,
            "muscle_group": e.muscle_group,
            "equipment": e.equipment,
            "type": e.type
        } for e in available_exercises
    ]
    # Add a virtual Rest exercise
    exercise_lib.append({
        "id": 0,
        "name": "Rest",
        "muscle_group": "None",
        "equipment": "None",
        "type": "rest"
    })
    
    exercise_lib_str = json.dumps(exercise_lib, indent=2)

    system_prompt = f"""
You are an expert fitness coach. Generate a 60-minute workout based on the provided parameters.

### ULTIMATE CONSTRAINTS (MANDATORY):
1. **DURATIONS (EXACT SECONDS)**:
   - **Warm-up**: 1 exercise of 300 seconds.
   - **Main Set**: EXACTLY 10 segments. Each segment is 300 seconds (5 min).
   - **Cool-down**: 1 exercise of 300 seconds.
   - **TOTAL MUST BE EXACTLY 3600 SECONDS.**
2. **EQUIPMENT**: Use ONLY exercises from the list below. Do NOT use any other exercises.
3. **FOCUS AREA**: At least 7 out of the 10 Main Set segments MUST be exercises targeting: {request.focus_area_id}. (This ensures >60% focus).
4. **FATIGUE MANAGEMENT**: Do NOT place two exercises targeting the same muscle group back-to-back. 
   - You MUST alternate between different exercises.
   - If you have multiple exercises for the focus area, rotate between them (e.g., A, B, A, B).
   - Use the "Rest" exercise (ID 0) or an antagonistic muscle group to break up focus exercises if needed.
5. **JSON FORMAT**: Return ONLY valid JSON. No preamble, no markdown.

### EXERCISE LIBRARY:
{exercise_lib_str}

### REQUIRED OUTPUT FORMAT:
{{
  "name": "FitFlow Generated Workout",
  "warm_up": [ {{ "exercise_id": int, "duration_seconds": 300, "notes": str }} ],
  "main_set": [ {{ "exercise_id": int, "sets": int, "reps": int, "duration_seconds": 300, "notes": str }} ],
  "cool_down": [ {{ "exercise_id": int, "duration_seconds": 300, "notes": str }} ]
}}
"""

    user_prompt = f"Generate a workout for focus area: {request.focus_area_id} using equipment: {', '.join(request.equipment_list)}."

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2 + (attempt * 0.1), # Increase temperature slightly on retries
            )
            content = completion.choices[0].message.content or "{}"
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
                
            workout_data = json.loads(content)
            
            # Internal validation check for retry
            errors = validate_workout(workout_data, request, available_exercises)
            if not errors:
                return workout_data
            
            logger.warning("Attempt %d validation failed: %s", attempt + 1, errors)
            if attempt == max_retries - 1:
                return workout_data # Return last attempt with errors for user visibility
                
        except Exception as e:
            logger.error("LLM generation attempt %d failed: %s", attempt + 1, e)
            if attempt == max_retries - 1:
                raise Exception(f"AI generation failed after {max_retries} attempts: {e}")
    
    return {} # Should not reach here


def validate_workout(
    workout: Dict[str, Any],
    request: FitFlowGenerateRequest,
    available_exercises: List[Exercise]
) -> List[str]:
    """
    Validates the generated workout against requirements.
    Returns a list of error messages.
    """
    errors = []
    exercise_map = {e.id: e for e in available_exercises}
    
    # 1. Check Hallucinations & Equipment
    all_items = workout.get("warm_up", []) + workout.get("main_set", []) + workout.get("cool_down", [])
    for item in all_items:
        ex_id = item.get("exercise_id")
        if ex_id not in exercise_map:
            errors.append(f"Hallucination detected: Exercise ID {ex_id} not in library.")
        else:
            ex = exercise_map[ex_id]
            # Equipment check is implicit if we only provide matching exercises to LLM, 
            # but good to double check.
            if ex.equipment and ex.equipment.lower() not in [eq.lower() for eq in request.equipment_list] and ex.equipment.lower() != "none":
                errors.append(f"Equipment mismatch: Exercise {ex.name} requires {ex.equipment}.")

    # 2. Duration Check
    warmup_time = sum(item.get("duration_seconds", 0) for item in workout.get("warm_up", []))
    main_time = sum(item.get("duration_seconds", 0) for item in workout.get("main_set", []))
    cool_time = sum(item.get("duration_seconds", 0) for item in workout.get("cool_down", []))
    
    if warmup_time != 300:
        errors.append(f"Warm-up duration is {warmup_time}s, expected 300s.")
    if main_time != 3000:
        errors.append(f"Main set duration is {main_time}s, expected 3000s.")
    if cool_time != 300:
        errors.append(f"Cool-down duration is {cool_time}s, expected 300s.")

    # 3. Focus Area Logic (>60% of main set)
    focus_main_time = 0
    for item in workout.get("main_set", []):
        ex = exercise_map.get(item.get("exercise_id"))
        if ex and request.focus_area_id.lower() in ex.muscle_group.lower():
            focus_main_time += item.get("duration_seconds", 0)
    
    if main_time > 0 and (focus_main_time / main_time) < 0.6:
        errors.append(f"Focus area engagement is {focus_main_time/main_time*100:.1f}%, expected >60%.")

    # 4. Fatigue Management (No back-to-back same muscle)
    last_muscle = None
    for item in workout.get("main_set", []):
        ex_id = item.get("exercise_id")
        if ex_id == 0:
            last_muscle = "rest"
            continue
            
        ex = exercise_map.get(ex_id)
        if ex:
            current_muscle = ex.muscle_group.lower()
            if last_muscle and current_muscle == last_muscle and current_muscle != "rest":
                errors.append(f"Fatigue risk: Back-to-back exercises for {current_muscle} ({ex.name}).")
            last_muscle = current_muscle

    return errors
