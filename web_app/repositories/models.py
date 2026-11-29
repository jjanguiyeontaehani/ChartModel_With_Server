from django.db import models
from django.utils import timezone


class ModelStatus(models.Model):
    model_name = models.CharField(max_length=100)
    last_trained = models.DateTimeField(auto_now=True)
    accuracy = models.FloatField()
    status = models.CharField(max_length=50)

    def __str__(self):
        output = f"{self.model_name} - Last Trained: {self.last_trained} - Accuracy: {self.accuracy} - Status: {self.status}"

        return output
    

class Stock(models.Model):
    symbol = models.CharField(max_length=10, unique=True)

    def __str__(self):
        return f"{self.symbol}"


class StockData(models.Model):
    """One 1h bar per (stock, time): an actual OHLCV bar or a model forecast.

    Predicted rows (``is_predicted=True``) carry only ``close`` (``open`` = last actual close the
    forecast started from); ``high``/``low``/``volume`` are NULL. ``horizon`` is the bar offset k
    (k-th future trading bar after the last actual bar), ``model_version`` identifies the checkpoint,
    ``created_at`` is when the forecast was written. Actual rows leave the forecast fields NULL.
    A new forecast replaces the previous forecast rows of the stock; an actual bar always overwrites
    a forecast at the same time, and a forecast never overwrites an actual bar.
    """
    stock = models.ForeignKey(Stock, on_delete=models.CASCADE)
    time = models.DateTimeField()
    open = models.FloatField(null=True, blank=True)
    high = models.FloatField(null=True, blank=True)
    low = models.FloatField(null=True, blank=True)
    close = models.FloatField()
    volume = models.BigIntegerField(null=True, blank=True)
    is_predicted = models.BooleanField(default=False)
    horizon = models.PositiveIntegerField(null=True, blank=True)
    model_version = models.CharField(max_length=255, null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        unique_together = ('stock', 'time')
        ordering = ['-time']
        indexes = [models.Index(fields=['stock', 'is_predicted', 'time'])]

    def __str__(self):
        suffix = f" (pred h={self.horizon})" if self.is_predicted else ""
        return f"{self.stock.symbol} - {self.time}{suffix}"

class CeleryTaskRecord(models.Model):
    task_id = models.CharField(max_length=50, unique=True)
    task_name = models.CharField(max_length=100)
    status = models.CharField(max_length=50)
    result = models.TextField(null=True, blank=True)

    def __str__(self):
        return f"Task {self.task_name} ({self.task_id}) - Status: {self.status}"