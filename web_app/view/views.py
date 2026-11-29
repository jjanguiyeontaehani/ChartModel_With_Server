from datetime import timedelta

from django.shortcuts import render
from django.utils import timezone

from model.config.config import load_config
from services.controller import retrieve_chart_points, retrieve_model_statuses, retrieve_stock_list_from_db

config = load_config()


def index(request):
    trained_models = retrieve_stock_list_from_db()

    # Aware lower bound; NO upper bound, so today's bars and every future forecast row are shown
    # (the old 'YYYY-MM-DD' end_date meant today 00:00 UTC and cut both off).
    now = timezone.now()
    start = now - timedelta(days=config.window_size)

    # Three queries in total (stock list, all bars, all statuses), independent of the symbol count.
    chart_data = retrieve_chart_points(trained_models, start)
    statuses = retrieve_model_statuses(trained_models)
    model_status = {
        symbol: {
            'is_trained': status['is_trained'],
            'last_trained': status['last_trained'].isoformat() if status['last_trained'] else None,
            'skill_score': status['skill_score'],
        }
        for symbol, status in statuses.items()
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
