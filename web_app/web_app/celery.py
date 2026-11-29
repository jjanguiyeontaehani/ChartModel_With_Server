from __future__ import absolute_import, unicode_literals

import logging
import os

from celery import Celery

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'web_app.settings')

app = Celery('web_app')

app.config_from_object('django.conf:settings', namespace='CELERY')  

app.autodiscover_tasks(['services'])  # services is not an INSTALLED_APP: name its tasks module explicitly

@app.task(bind=True)
def debug_task(self):
    logging.getLogger(__name__).info('Request: %r', self.request)