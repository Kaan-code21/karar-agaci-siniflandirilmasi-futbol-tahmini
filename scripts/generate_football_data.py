import csv
import random
from pathlib import Path


SEED = 42
ROWS = 400
random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "football_matches.csv"


def missing_value(value, probability=0.025):
    return "" if random.random() < probability else value


def generate_match():
    league = random.choice(["Premier League", "La Liga", "Süper Lig", "Serie A"])
    match_time = random.choice(["Öğleden Sonra", "Akşam"])
    weather = random.choice(["Açık", "Yağmurlu", "Bulutlu"])

    league_strength = {
        "Premier League": 1.2,
        "La Liga": 1.1,
        "Süper Lig": 0.9,
        "Serie A": 1.0,
    }[league]
    weather_effect = -1 if weather == "Yağmurlu" else 0

    home_shots = max(3, round(random.gauss(14 * league_strength, 4)))
    away_shots = max(3, round(random.gauss(11 / league_strength, 4)))
    home_on_target = max(0, round(home_shots * random.uniform(0.28, 0.52)))
    away_on_target = max(0, round(away_shots * random.uniform(0.25, 0.48)))
    home_possession = round(
        max(35, min(65, random.gauss(52, 7))),
        1,
    )
    home_corners = max(0, round(random.gauss(home_shots * 0.38, 2)))
    away_corners = max(0, round(random.gauss(away_shots * 0.35, 2)))
    home_fouls = max(5, round(random.gauss(12, 3)))
    away_fouls = max(5, round(random.gauss(12, 3)))
    home_yellow = max(0, round(random.gauss(2.1, 1.2)))
    away_yellow = max(0, round(random.gauss(2.1, 1.2)))

    home_score = (
        home_on_target * 0.42
        + home_possession * 0.035
        + home_corners * 0.08
        + weather_effect
        + random.gauss(0, 1.5)
    )
    away_score = (
        away_on_target * 0.42
        + (100 - home_possession) * 0.035
        + away_corners * 0.08
        + random.gauss(0, 1.5)
    )

    result = "Ev Sahibi Kazanır" if home_score > away_score + 0.8 else "Ev Sahibi Kazanamaz"

    return {
        "Home_Shots": missing_value(home_shots),
        "Away_Shots": missing_value(away_shots),
        "Home_Shots_On_Target": missing_value(home_on_target),
        "Away_Shots_On_Target": missing_value(away_on_target),
        "Home_Possession": missing_value(home_possession),
        "Home_Corners": missing_value(home_corners),
        "Away_Corners": missing_value(away_corners),
        "Home_Fouls": missing_value(home_fouls),
        "Away_Fouls": missing_value(away_fouls),
        "Home_Yellow_Cards": missing_value(home_yellow),
        "Away_Yellow_Cards": missing_value(away_yellow),
        "League": missing_value(league),
        "Match_Time": missing_value(match_time),
        "Weather": missing_value(weather),
        "Result": result,
    }


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Home_Shots", "Away_Shots", "Home_Shots_On_Target",
        "Away_Shots_On_Target", "Home_Possession", "Home_Corners",
        "Away_Corners", "Home_Fouls", "Away_Fouls",
        "Home_Yellow_Cards", "Away_Yellow_Cards", "League",
        "Match_Time", "Weather", "Result",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(generate_match() for _ in range(ROWS))
    print(f"{ROWS} futbol maçı oluşturuldu: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
