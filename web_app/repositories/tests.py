"""ModelStatus (R1): Stock FK, settable last_trained, skill score; settings from the environment."""
import datetime as dt
import os
import subprocess
import sys

from django.test import SimpleTestCase, TestCase
from django.utils import timezone

from repositories.models import ModelStatus, Stock
from services.controller import retrieve_model_status_from_db

WEB_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


class ModelStatusTests(TestCase):
    def test_fk_reverse_accessor_and_explicit_last_trained(self):
        stock = Stock.objects.create(symbol='AAA')
        when = timezone.now() - dt.timedelta(days=3)
        row = ModelStatus.objects.create(stock=stock, model_name='AAA', last_trained=when,
                                         skill_score=0.012, status='Trained')
        row.refresh_from_db()
        self.assertEqual(row.last_trained, when)  # not overwritten (no auto_now)
        row.status = 'Trained'
        row.save()
        row.refresh_from_db()
        self.assertEqual(row.last_trained, when)  # still not touched on save
        self.assertEqual(list(stock.modelstatus_set.all()), [row])

    def test_retrieve_returns_newest_status_with_skill_score(self):
        stock = Stock.objects.create(symbol='BBB')
        now = timezone.now()
        ModelStatus.objects.create(stock=stock, model_name='BBB', last_trained=now - dt.timedelta(days=1),
                                   skill_score=-0.5, status='Trained', model_path='old.pth')
        ModelStatus.objects.create(stock=stock, model_name='BBB', last_trained=now, skill_score=0.03,
                                   status='Trained', model_path='new.pth')
        ModelStatus.objects.create(stock=Stock.objects.create(symbol='CCC'), model_name='CCC',
                                   last_trained=now + dt.timedelta(days=1), skill_score=0.9, status='Trained')
        info = retrieve_model_status_from_db('BBB')
        self.assertTrue(info['is_trained'])
        self.assertEqual(info['last_trained'], now)
        self.assertAlmostEqual(info['skill_score'], 0.03)
        self.assertEqual(info['model_path'], 'new.pth')

    def test_retrieve_without_status_or_stock(self):
        Stock.objects.create(symbol='DDD')
        for sym in ('DDD', 'MISSING'):
            info = retrieve_model_status_from_db(sym)
            self.assertFalse(info['is_trained'])
            self.assertIsNone(info['last_trained'])
            self.assertIsNone(info['skill_score'])


class SettingsFromEnvironmentTests(SimpleTestCase):
    """Settings are imported in a fresh interpreter (argv != 'test') with a controlled environment."""

    def _import_settings(self, **env):
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith('DJANGO_') and k != 'CELERY_BROKER_URL'}
        clean.update(env)
        code = ("import sys; sys.argv = ['manage.py', 'runserver']; import web_app.settings as s; "
                "print(s.DEBUG, s.ALLOWED_HOSTS, s.CELERY_BROKER_URL.split(':')[0], "
                "s.SECRET_KEY == 'from-env')")
        return subprocess.run([sys.executable, '-c', code], cwd=WEB_APP_DIR, env=clean,
                              capture_output=True, text=True, timeout=60)

    def test_missing_secret_raises_when_not_debug(self):
        proc = self._import_settings()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('DJANGO_SECRET_KEY', proc.stderr)
        self.assertIn('ImproperlyConfigured', proc.stderr)

    def test_debug_uses_dev_defaults(self):
        proc = self._import_settings(DJANGO_DEBUG='1')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith('True'))
        self.assertIn('127.0.0.1', proc.stdout)

    def test_production_values_from_environment(self):
        proc = self._import_settings(DJANGO_SECRET_KEY='from-env', DJANGO_DEBUG='0',
                                     DJANGO_ALLOWED_HOSTS='example.com, www.example.com',
                                     CELERY_BROKER_URL='redis://localhost:6379/0')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "False ['example.com', 'www.example.com'] redis True")

    def test_missing_broker_raises_when_not_debug(self):
        proc = self._import_settings(DJANGO_SECRET_KEY='from-env')
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('CELERY_BROKER_URL', proc.stderr)
