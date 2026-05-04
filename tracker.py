"""
tracker.py — Daily Calorie Tracking Module
==========================================
SQLite-backed meal logging and daily calorie aggregation.
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path


DB_PATH = Path("data/calorie_tracker.db")


def _get_connection():
    """Get a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the meals table if it doesn't exist."""
    conn = _get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS meals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            food_name TEXT NOT NULL,
            meal_type TEXT NOT NULL,
            calories REAL NOT NULL,
            protein REAL DEFAULT 0,
            carbs REAL DEFAULT 0,
            fats REAL DEFAULT 0,
            fiber REAL DEFAULT 0,
            serving_size TEXT,
            confidence REAL DEFAULT 0,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            date TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def add_meal(food_name, meal_type, calories, protein=0, carbs=0, fats=0,
             fiber=0, serving_size="", confidence=0):
    """Add a meal entry to the tracker.

    Args:
        food_name: Name of the food item
        meal_type: One of 'Breakfast', 'Lunch', 'Dinner', 'Snack'
        calories: Calorie count (kcal)
        protein, carbs, fats, fiber: Macronutrient values (grams)
        serving_size: Human-readable serving size
        confidence: Model confidence (0-1)
    """
    init_db()
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _get_connection()
    conn.execute("""
        INSERT INTO meals (food_name, meal_type, calories, protein, carbs, fats,
                          fiber, serving_size, confidence, date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (food_name, meal_type, calories, protein, carbs, fats,
          fiber, serving_size, confidence, today))
    conn.commit()
    conn.close()


def get_today_meals():
    """Get all meals logged today.

    Returns:
        List of dicts with meal information
    """
    init_db()
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _get_connection()
    cursor = conn.execute("""
        SELECT * FROM meals WHERE date = ? ORDER BY timestamp DESC
    """, (today,))
    meals = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return meals


def get_daily_totals():
    """Get aggregated nutrition totals for today.

    Returns:
        dict with total calories, protein, carbs, fats, fiber, and meal count
    """
    init_db()
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _get_connection()
    cursor = conn.execute("""
        SELECT
            COUNT(*) as meal_count,
            COALESCE(SUM(calories), 0) as total_calories,
            COALESCE(SUM(protein), 0) as total_protein,
            COALESCE(SUM(carbs), 0) as total_carbs,
            COALESCE(SUM(fats), 0) as total_fats,
            COALESCE(SUM(fiber), 0) as total_fiber
        FROM meals WHERE date = ?
    """, (today,))
    row = cursor.fetchone()
    conn.close()

    return {
        "meal_count": row["meal_count"],
        "total_calories": round(row["total_calories"], 1),
        "total_protein": round(row["total_protein"], 1),
        "total_carbs": round(row["total_carbs"], 1),
        "total_fats": round(row["total_fats"], 1),
        "total_fiber": round(row["total_fiber"], 1),
    }


def get_meals_by_type():
    """Get today's meals grouped by meal type.

    Returns:
        dict mapping meal_type -> list of meals
    """
    meals = get_today_meals()
    grouped = {"Breakfast": [], "Lunch": [], "Dinner": [], "Snack": []}
    for meal in meals:
        meal_type = meal.get("meal_type", "Snack")
        if meal_type in grouped:
            grouped[meal_type].append(meal)
        else:
            grouped["Snack"].append(meal)
    return grouped


def get_history(days=7):
    """Get daily calorie summary for the last N days.

    Args:
        days: Number of past days to retrieve

    Returns:
        List of dicts with date and daily totals
    """
    init_db()
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    conn = _get_connection()
    cursor = conn.execute("""
        SELECT
            date,
            COUNT(*) as meal_count,
            ROUND(SUM(calories), 1) as total_calories,
            ROUND(SUM(protein), 1) as total_protein,
            ROUND(SUM(carbs), 1) as total_carbs,
            ROUND(SUM(fats), 1) as total_fats
        FROM meals
        WHERE date >= ?
        GROUP BY date
        ORDER BY date DESC
    """, (start_date,))
    history = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return history


def delete_meal(meal_id):
    """Delete a specific meal entry by ID."""
    conn = _get_connection()
    conn.execute("DELETE FROM meals WHERE id = ?", (meal_id,))
    conn.commit()
    conn.close()


def clear_today():
    """Clear all meals logged today."""
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _get_connection()
    conn.execute("DELETE FROM meals WHERE date = ?", (today,))
    conn.commit()
    conn.close()
