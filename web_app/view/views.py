import os
import sys
from datetime import timedelta

import pandas as pd
from django.shortcuts import render
from django.utils import timezone

from services.controller import retrieve_stock_data_from_db, retrieve_model_status_from_db, retrieve_stock_list_from_db

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.config.config import load_config
config = load_config()


def chart_points(df: pd.DataFrame) -> list[dict]:
    """Chart DataFrame -> ``[{'date', 'close', 'isPredicted'}]`` (the shape index.html expects)."""
    if df is None or df.empty:
        return []
    return [
        {'date': str(d), 'close': None if pd.isna(c) else float(c), 'isPredicted': bool(p)}
        for d, c, p in zip(df['Date'], df['close'], df['is_predicted'].fillna(False))
    ]


def index(request):
    trained_models = retrieve_stock_list_from_db()

    # Aware lower bound; NO upper bound, so today's bars and every future forecast row are shown
    # (the old 'YYYY-MM-DD' end_date meant today 00:00 UTC and cut both off).
    now = timezone.now()
    start = now - timedelta(days=config.window_size)

    chart_data = {}
    model_status = {}
    for symbol in trained_models:
        chart_data[symbol] = chart_points(retrieve_stock_data_from_db(symbol, start, None))
        status = retrieve_model_status_from_db(symbol)
        model_status[symbol] = {
            'is_trained': status['is_trained'],
            'last_trained': status['last_trained'].isoformat() if status['last_trained'] else None,
            'skill_score': status['skill_score'],
        }

    context = {
        "page_title": "Stock Prediction Dashboard",
        "trained_models": trained_models,
        "chart_data": chart_data,
        "model_status": model_status,
        "start_date": start.strftime('%Y-%m-%d'),
        "end_date": f"{now.strftime('%Y-%m-%d')} (+예측)",
    }
    return render(request, 'index.html', context)
