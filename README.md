# ChartModel With Server

미국 주식의 1시간봉으로 **종가 변화(log return)** 를 예측하는 decoder-only causal Transformer(RoPE)와, 예측을 DB에 저장해 차트로 보여주는 Django + Celery 대시보드다. 이 저장소는 모델 코드와 서빙 코드를 함께 두며, 투자 조언이 아니다.

> **상태와 결과**: 이 저장소의 테스트는 합성 데이터만 쓴다. 실데이터 연구(방향 신호, 변동성 예측, 리스크 레이어)는 형제 저장소 `Sample_Chart_Model`에서 했고 결론은 다음과 같다: **방향/가격 예측에는 edge가 없다**(persistence 대비 skill ≈ 0, B&H를 이기지 못함). 변동성 예측은 HAR 기준선보다 낫고(64종목 통합 HGB > HAR-X), 변동성 타깃 노출은 주로 평균 노출을 줄여 MDD를 낮출 뿐 Sharpe는 B&H와 같다. 따라서 이 웹앱이 보여주는 가격 예측은 참고용 시연이며 신뢰할 수 있는 신호로 보면 안 된다. 수정 이전의 `.pth` 체크포인트는 호환되지 않는다.

## 빠른 시작

Python ≥ 3.11, [uv](https://docs.astral.sh/uv/). 의존성은 `pyproject.toml` 한 곳에서만 관리한다(`requirements.txt` 없음).

```bash
uv sync --extra web --extra dev        # 코어 + Django/Celery + pytest (코어만: uv sync, 노트북 도구: --extra notebook)
```

- torch는 `pyproject.toml`의 `[[tool.uv.index]]`/`[tool.uv.sources]`로 **CUDA 13.0(`cu130`) 인덱스에 고정**돼 있고 `uv.lock`도 이 빌드를 가리킨다. GPU 학습은 위 `uv sync`만으로 된다(CUDA가 없으면 CPU로 동작하지만 휠이 크다). 다른 CUDA/CPU 빌드가 필요하면 위 두 항목을 바꾼다. 별도 GPU venv를 쓰는 경우(`.venv-gpu`)도 같은 방식으로 CUDA torch를 설치한다.
- 최소 버전은 테스트에 사용한 버전이다(torch 2.9.0, numpy 2.3.4, pandas 2.3.3, Django 5.2.8, Celery 5.5.3, pytest 9.x).
- Alpaca 키: `.env.example`을 `.env`로 복사해 `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`를 채운다(값은 커밋하지 않는다, `.env`는 git 제외). 웹앱 환경변수는 [웹 앱](#웹-앱-django--celery) 절 참고.

## 데이터

| 출처 | 용도 | 위치 |
|---|---|---|
| **Alpaca** (SIP, `adjustment=all`, 09:30 기준 정규장 1h, 2016~현재) | 학습·평가용 장기 데이터 | `data/alpaca/`(git 제외) |
| yfinance (최근 730일 1h) | 웹앱의 실시간 갱신, `model.predict`, 예제 | `data/raw/`(git 제외) |

- **두 출처를 섞지 않는다.** yfinance 1h는 배당 보정이 없고 받은 시점의 분할 기준이라 Alpaca `all` 파일과 가격이 다르다(AAPL 배당 몫 약 0.44%, TQQQ 2025-11 2:1 분할 → 2배). 한 실험은 한 출처만 쓴다.
- **분할·배당이 생긴 뒤에는 `--refresh`로 전체를 다시 받는다.** 이어받기는 마지막 거래일부터 받아 합치므로 과거 구간과 보정 기준이 어긋난다(TQQQ처럼 분할이 잦은 종목 특히).
- 웹앱의 실시간 갱신·학습 요청은 기본 yfinance이며 `CHARTMODEL_DATA_SOURCE=alpaca`로 Alpaca(SIP)로 전환할 수 있다(웹 앱 절 참고). `model.predict` CLI는 yfinance를 쓴다.

```bash
cp .env.example .env     # ALPACA_API_KEY / ALPACA_SECRET_KEY 입력
python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today --out data/alpaca
python -m data.fetch_alpaca --symbols TQQQ --start 2016-01-01 --end today --out data/alpaca --refresh
python -m data.fetch_data --ticker AAPL --resolution 1h        # yfinance -> data/raw/
```

Alpaca 수집기(`data/fetch_alpaca.py`, `requests`로 REST 직접 호출):
- 키 발급: alpaca.markets 가입 → Paper Trading → API Keys(무료, 입금 불필요). 환경변수가 `.env`보다 우선하고(`--env-file PATH`로 다른 파일), 키는 출력·로그·예외에 넣지 않는다.
- **봉 정의**: 기본 `--timeframe 1h`는 30분봉을 받아 09:30 ET 기준 정규장 1h봉으로 묶는다(09:30-10:30 … 14:30-15:30, 15:30-16:00 반봉 → 하루 7봉; 13:00 조기 폐장일 4봉). `--timeframe 1Hour`는 원본 정시 정렬 봉이며 파일 태그가 `1hclock`이라 섞이지 않는다.
- **`Date`** 는 봉 시작 시각을 UTC로 바꿔 시 단위로 내린 tz 없는 문자열이라 yfinance CSV와 같은 규칙이다(하류 코드가 두 출처를 같게 다룸).
- 출력 `{out}/{SYMBOL}_1h_alpaca_{start}_{end}.csv`, 열은 `fetch_data.py`와 같다(로더는 OHLCV만 읽음).
- 옵션: `--feed sip|iex`(기본 `sip`; `iex`는 2016년 데이터가 없고 거래량이 작음), `--adjustment all|split|dividend|raw`(기본 `all`), `--include-extended`(=`--all-hours`, `1Hour`에서만), `--refresh`(=`--no-resume`).
- 동작: 연 단위 분할·페이지네이션, 429/5xx 지수 백오프(최대 6회), 최근 15분 때문에 SIP가 403이면 끝 시각을 지금-16분으로 줄여 1회 재요청. 이어받기는 마지막 거래일 전체를 버리고 그날 00:00 ET부터 다시 받는다.
- 한계: 조기 폐장일의 12:30-13:00 반봉은 Alpaca 파일에만 있다. 조기 폐장 규칙(7/3·12/24 월~목, 추수감사절 다음 날) 밖의 임시 단축 거래는 반영하지 않는다.

## 프로젝트 구조

```
yfinance / Alpaca ─► data/raw, data/alpaca (OHLCV CSV)
        │ data/features.py  build_feature_frame()  ← 학습·평가·예측·웹앱 공용
        ▼  지표 재계산 → stationary 피처 → warm-up 49행 제거
model/evaluate.py  시간순 분할(train/val/test, purge gap ≥ max(future_offset)), train으로만 스케일러 적합
        ▼
model/train.py  window_size 봉(+ 종목·시간 피처) → 인과 TransformerModel → 모든 위치에서 k=1..max(offset) log return
        ▼  model/trained/<name>.pth (format v3: 가중치+config+피처 목록+스케일러+종목 vocab+구조 플래그)
   ┌────┴─────────────────┐
   ▼                      ▼
model/evaluate.py    model/predict.py / web_app (Celery) → DB(StockData, is_predicted=True) → Django 대시보드
지표 + baseline → runs/metrics.jsonl
```

| 경로 | 내용 |
|---|---|
| `model/config/config.py` | `ModelConfig`(모든 하이퍼파라미터, 필드별 주석) + `load_config()` |
| `model/transformer.py` | Decoder-only Transformer (RoPE) |
| `model/train.py` | 학습 CLI + `fit()`, `load_data`, `train_model` |
| `model/evaluate.py` | 시간순 분할, baseline, offset별 지표, JSONL 로그, 평가 CLI |
| `model/checkpoint.py` | 체크포인트 저장/로드(구형은 `IncompatibleCheckpointError`) |
| `model/predict.py` | 최신 window로 미래 종가 예측(CLI는 yfinance 사용) |
| `data/features.py`, `trading_calendar.py` | 공용 전처리, 미국 정규장 캘린더 |
| `data/fetch_data.py`, `fetch_alpaca.py`, `preprocess.py` | yfinance 수집, Alpaca 수집, 전처리 CLI(둘 다 웹앱 실시간 갱신에도 쓰인다) |
| `web_app/` | Django + Celery 서빙(`services`, `repositories`, `view`) |
| `configs/example.toml` | 실험 설정 예시 |
| `tests/`, `scripts/test.ps1`, `scripts/test.sh` | pytest(합성 데이터, CPU), 전체 테스트 래퍼 |

모든 CLI는 저장소 루트에서 모듈로 실행한다(`python -m model.train`, `python -m data.fetch_alpaca` 등). 스크립트 경로로 직접 실행(`python model/train.py`)은 지원하지 않는다.

## 설정 (Config)

기본값은 `ModelConfig`에 있고 필드마다 설명 주석이 있다. 우선순위: `코드 기본값` < `설정 파일(.toml/.json)` < `CLI 플래그 / --set`. 알 수 없는 키는 오류다. 설정 파일 경로는 `--config` 또는 환경변수 `CHARTMODEL_CONFIG`로 준다(**웹앱은 이 환경변수로 설정을 읽는다**).

```bash
python -m model.train --data data/raw/AAPL_1h_X.csv --config configs/example.toml --epoch 5 --set learning_rate=0.001
```

주요 기본값(작은 데이터에 맞춘 값이며 실데이터로 튜닝하지 않았다): `dim_model/dim_ff/num_layers/num_heads` 128/256/2/4(약 0.3M 파라미터), `dropout` 0.2, `learning_rate` 3e-4 → `min_learning_rate` 1e-5(warmup 5% 후 cosine), `weight_decay` 0.05(norm·bias·embedding 제외), `grad_clip` 1.0, `epoch` 최대 100 + `early_stopping_patience` 10, `dense_loss` true(`min_context` 16), `patch_len` 1, 종목/시간 임베딩 켬(`symbol_dropout` 0.1, `calendar_timezone` America/New_York), `amp` false, `preload_to_device` true. 전체 목록은 `model/config/config.py`.

## 학습 · 평가 · 예측

```bash
# 학습: 종목 CSV 1개 이상(종목별 시간순 분할). 체크포인트는 --out 또는 model/trained/<첫 CSV 이름>.pth
python -m model.train --data data/raw/AAPL_1h_<기간>.csv data/raw/GOOGL_1h_<기간>.csv --config configs/example.toml
# 저장된 체크포인트 평가(스케일러는 체크포인트 것을 그대로 사용, 재적합 안 함)
python -m model.evaluate --checkpoint model/trained/AAPL_1h_<기간>.pth --data data/raw/AAPL_1h_<기간>.csv --split test
# 최신 시세로 예측(yfinance 접속 필요)
python -m model.predict --ticker AAPL
```

- 학습 진입점은 `model.train.fit()` 하나이며 CLI와 웹앱(`services.controller.train_model`)이 같이 쓴다.
- 매 epoch 끝에 학습 목표와 같은 지표(정규화 log return MSE)를 val에서 계산해 가장 낮은 가중치를 보관하고 patience 동안 개선이 없으면 멈춘다. 끝나면 best 가중치로 **test를 한 번만** 평가하고 저장한다.
- `num_seeds > 1`이면 seed, seed+1, …, `walk_forward_folds > 1`이면 확장 창 fold(시간순 분할 전용)로 반복한다. 저장되는 체크포인트는 마지막 fold에서 val 지표가 가장 낮은 seed다.
- 지표: 학습 종료와 `model.evaluate`마다 `runs/metrics.jsonl`에 한 줄(JSON) 추가(git 커밋, config, split, 체크포인트 경로, offset별 MSE/MAE/방향 정확도, baseline 대비 skill). 다중 실행이면 `record_type: "multi_run_summary"` 줄이 추가된다(`--log-path ""`로 끔). baseline은 persistence, drift, always-up, 다수 클래스이며 의미 있는 모델이면 persistence skill score > 0이어야 한다.
- TensorBoard: `logs/seed_<seed>/window_<window>/`(`--no-tensorboard`로 끔). `runs/`, `logs/`, `data/raw/`, `model/trained/`는 git 제외.

### 설계 요약

- **입력/타깃**: 원 가격 대신 비율·수익률 피처(`ModelConfig.feature_cols`). 피처 z-score와 타깃 std는 **train 구간만** 적합한다(전 종목 합산). 타깃은 `log(close_{t+k}/close_t)/train_std_k`, 출력은 linear이며 0이 "변화 없음"이다.
- **분할**: 종목별 시간순 0.7/0.15/0.15, 경계에 `max(future_offset)`봉 이상의 purge gap. window가 분할·종목 경계를 넘지 않는다.
- **인과 모델**: attention은 항상 causal(SDPA `is_causal=True`), 입력 Conv1d(k=3)는 왼쪽만 padding한다. 출력은 모든 위치에서 "그 봉에서 낸 예측"이다. dense loss는 모든 위치에서 학습하되 분할 끝을 넘는 타깃은 mask한다. **val 목표·평가·예측은 마지막 위치만** 쓰므로 train loss(dense)와 val 값은 직접 비교할 수 없다.
- **종목·시간 임베딩**: 종목 vector(파일명 앞부분으로 vocab, 미등록은 UNK 0), 시각·요일 embedding, 직전 봉과의 간격 `log1p(시간)`. 시간 피처는 봉 시각만으로 계산한다(`data/features.py::calendar_features`).
- **체크포인트 format v3**: 구형(state_dict만)과 v2(양방향 attention·대칭 conv)는 `IncompatibleCheckpointError`로 거부한다. 재학습이 필요하다. 예전에 추적되던 구형(v1) `web_app/model/trained/{AAPL,GOOGL}_model.pth`는 로더가 거부하므로 git에서 제거했다(체크포인트는 `.gitignore` 대상).

## 웹 앱 (Django + Celery)

```bash
uv sync --extra web
cd web_app
export DJANGO_DEBUG=1                 # 로컬 개발. PowerShell: $env:DJANGO_DEBUG = '1'
python manage.py migrate              # web_app/db.sqlite3 생성 (git 미추적)
python manage.py runserver            # 대시보드 http://127.0.0.1:8000/

# 별도 터미널(브로커 필요. DEBUG 기본값: RabbitMQ amqp://guest:guest@localhost:5672//). 모두 web_app/에서 실행
celery -A web_app worker -Q celery -l info -P solo   # 예측·데이터 갱신 큐(기본). Windows는 -P solo 권장
celery -A web_app worker -Q train  -l info -P solo -n train@%h   # 학습 전용 큐(GPU 작업, 동시 1개)
celery -A web_app beat -l info                       # 주기 실행(아래 스케줄). beat는 프로세스 1개만
```

**큐/스케줄**: `train_on_request`만 `train` 큐로 라우팅되고(`CELERY_TASK_ROUTES`) 나머지는 기본 `celery` 큐다. 학습이 오래 걸려도 예측·갱신 워커가 막히지 않는다. beat는 `update_models`를 기본 **미국 장중 매시 5분**(`5 13-21 * * mon-fri`, UTC → EDT/EST 모두 09:30~16:00 ET를 덮음)에 실행한다. `CHARTMODEL_UPDATE_CRON`("분 시 일 월 요일", UTC)으로 바꾸고 `off`면 끈다. 휴장일에는 새 봉이 없어 갱신이 빈 결과로 끝난다.

> **SQLite 동시성**: 기본 DB는 SQLite(개발용)다. 워커 여러 개와 웹 서버가 동시에 쓰면 `database is locked`가 날 수 있으므로 운영에서는 PostgreSQL을 권장한다(`DATABASES`만 바꾸면 되며 `bulk_create(update_conflicts=True)` upsert는 Django 4.1+에서 SQLite/PostgreSQL 모두 지원).

**환경변수**(`web_app/.env.example`; 이 프로젝트는 `.env`를 자동으로 읽지 않으므로 셸/프로세스 관리자 환경에 넣는다. 실제 값은 커밋 금지):

| 변수 | 설명 |
|---|---|
| `DJANGO_SECRET_KEY` | DEBUG가 아니면 필수(없으면 시작 시 `ImproperlyConfigured`). DEBUG 또는 `manage.py test`에서만 개발용 기본 키 사용 |
| `DJANGO_DEBUG` | `1/true/yes/on`이면 DEBUG. 기본 꺼짐 |
| `DJANGO_ALLOWED_HOSTS` | 쉼표 구분 호스트. DEBUG이고 비어 있으면 localhost만 허용 |
| `CELERY_BROKER_URL` | DEBUG가 아니면 필수. 예: `redis://localhost:6379/0`(redis 패키지 필요) |
| `CHARTMODEL_CONFIG` | 선택. 웹앱이 읽는 모델/학습 설정 파일(TOML/JSON) |
| `CHARTMODEL_DATA_SOURCE` | `yfinance`(기본) 또는 `alpaca`. 실시간 갱신·학습 데이터 출처. 아래 참고 |
| `CHARTMODEL_ALPACA_FEED` | `alpaca`일 때 피드(기본 `sip`) |
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | `alpaca`일 때 워커 환경에 필요(출력·로그 안 함) |
| `CHARTMODEL_UPDATE_CRON` | beat 스케줄(기본 `5 13-21 * * mon-fri`, `off`로 끔) |
| `CHARTMODEL_FETCH_OVERLAP_DAYS` | 증분 갱신 시 마지막 봉 이전으로 다시 받는 일수(기본 2, 늦은 보정 반영) |

> **보안: 예전에 `settings.py`에 하드코딩되어 커밋된 `SECRET_KEY`는 git 기록에 남아 있으므로 유출된 것으로 간주해야 한다.** 그 키를 쓴 배포가 있었다면 **새 키로 교체(rotate)** 한다(세션·서명 토큰이 무효화된다). 새 키 생성: `python -c "from django.core.management.utils import get_random_secret_key as g; print(g())"`.

**구성**: `services`(`controller` 데이터·학습 흐름, `tasks` Celery 작업), `repositories`(모델·migration `0001`~`0005`), `view`(대시보드 + `app_filters`). 모델/데이터 패키지(`model`, `data`)는 `settings.py`가 저장소 루트를 `sys.path`에 한 번 추가해 import한다. Celery 결과 백엔드는 `django-db`(`django_celery_results`). `CeleryTaskRecord` 모델은 어디서도 쓰이지 않지만 삭제하려면 migration이 필요해 남겨 두었다(다음 migration 때 제거 가능).

**작업**
- `train_on_request.delay('AAPL')`: yfinance로 받아 학습 → `web_app/model/trained/<SYMBOL>_model.pth` 저장 → 그 종목만 `predict_for_symbol`을 큐에 넣는다(실행: `python manage.py shell`).
- `update_models.delay()`: DB의 모든 종목을 갱신·예측한다. 종목별 `try/except`로 실패를 격리하고 종목별 결과 dict를 반환한다. beat가 장중 매시 자동 실행한다.
- **증분 갱신**: DB에 실제 봉이 있으면 마지막 봉 `- CHARTMODEL_FETCH_OVERLAP_DAYS`일부터만 내려받고(없거나 `force=True`일 때만 729일 전체), 아직 형성 중인 시간봉(라벨+90분이 미래)은 저장하지 않는다. 오늘 봉도 포함한다(예전엔 오늘 0시 이전까지만 받았다).
- **모델 캐시**: 예측 경로는 체크포인트를 워커 프로세스 안에서 (경로, 수정시각, 크기) 키로 캐시하고(`model.checkpoint.load_checkpoint_cached`, 최대 8개) 추론은 `torch.inference_mode`로 돌린다. 파일이 재학습으로 바뀌면 자동으로 다시 읽는다.
- 체크포인트는 `<SYMBOL>_model.pth` 또는 `<SYMBOL>_model_<태그>.pth` 중 수정 시각이 가장 최신인 것을 쓴다(정확히 그 종목만 매칭: `GOOG`가 `GOOGL`을 집지 않음). 학습 CSV는 작업의 작업 디렉터리 기준 `data/raw/`(보통 `web_app/data/`, git 제외)에 저장된다.

**데이터 출처 전환**: 기본은 yfinance다(소유자 결정 전). `CHARTMODEL_DATA_SOURCE=alpaca`면 `data/fetch_alpaca.py`(SIP, 09:30 기준 정규장 시간봉)로 갱신한다. 봉 경계는 yfinance 1h·Alpaca 학습 CSV와 같아(라벨 = 봉 시작 UTC 시각을 시 단위로 내림) 학습/서빙 데이터가 어긋나지 않는다. 가격 조정 기준은 출처마다 다를 수 있으므로 학습 데이터와 같은 출처를 쓰는 것을 권장한다. Alpaca는 `1h`만 지원한다.

**예측 저장**: `StockData`에 실제 봉과 예측 봉을 `(stock, time)` 유일 키로 같은 테이블에 둔다. 예측 행은 `is_predicted=True`, `close`와 `open`(= 예측 시작 시점의 마지막 실제 종가), `horizon`(k번째 미래 거래 봉), `model_version`(`파일명@수정시각`), `created_at`만 채우고 `high/low/volume`은 NULL이다. 새 예측은 그 종목의 이전 예측 행을 지우고 다시 쓰며, 실제 봉이 들어오면 같은 시각의 예측을 덮어쓰고 예측은 실제 봉을 덮어쓰지 않는다. 실제 봉은 최근 `max(300, required_history_bars)`개만 유지한다. 저장은 `bulk_create(update_conflicts=True)` 한 문장 upsert다. 학습이 끝나면 `ModelStatus`(종목 FK, `last_trained`, `skill_score` = test persistence skill score, `metrics` JSON, `model_path`)에 한 줄이 추가된다.

**거래 캘린더**(`data/trading_calendar.py`): 예측 시각은 외부 패키지 없이 NYSE 규칙으로 만든다. 주말, 휴장(신정, MLK, 대통령의 날, 성금요일, 메모리얼, 준틴스(2022~), 독립기념일, 노동절, 추수감사절, 성탄, 토/일 대체 휴일 규칙), 조기 폐장(13:00: 7/3·추수감사절 다음 날·12/24 월~목)을 반영한다. 봉 라벨은 시 단위로 내린 09:00~15:00 ET(하루 7개, 조기 폐장일 4개)다. `SPECIAL_CLOSURES` 밖의 임시 휴장과 장전/장후 거래는 반영하지 않는다.

**화면**: 이미 DB에 있는 종목만 차트로 보여주고 학습 요청 UI는 없다. 대시보드는 종목 수와 무관하게 쿼리 3개(종목 목록, 전체 봉, 전체 상태)이며 차트에 쓰지 않는 지표는 계산하지 않는다. 차트 조회는 `now - window_size일` 하한만 두고 상한이 없어 오늘 봉과 모든 미래 예측 행이 보인다.

> **`web_app/db.sqlite3`는 더 이상 git이 추적하지 않는다.** 소유자 체크아웃에 이 브랜치를 merge하면 추적 해제된 파일이 작업 트리에서 삭제될 수 있으므로 **merge 전에 `db.sqlite3`를 백업**한다(merge 후 복원하거나 `migrate`로 재생성).

## 테스트

모든 테스트는 CPU, 합성 데이터, 네트워크 없이 약 10초 안팎이다.

```bash
uv run --extra web --extra dev python -m pytest                       # 저장소 루트: 설정, 피처, 분할/지표, 체크포인트, 학습 스텝, Alpaca(mock), 엔드투엔드 스모크
cd web_app && uv run --extra web --extra dev python manage.py test    # Django 테스트(임시 in-memory DB, 환경변수 없이 실행됨)
powershell -File scripts/test.ps1        # 위 둘을 한 번에 (Windows)
sh scripts/test.sh                       # POSIX (활성화된 환경 필요)
```

`tests/test_pipeline_smoke.py`가 합성 CSV → 전처리 → 학습 → 저장 → 로드 → 평가 → 예측 전체를 돌린다. `tests/test_causal_arch.py`는 인과성(t+1 이후 입력을 바꿔도 t 이하 출력 불변), dense 타깃 mask, 체크포인트 v3 왕복·v2 거부 등을 검사한다. 느린 테스트는 `@pytest.mark.slow`(현재 없음). GPU·AMP 경로와 실데이터 학습은 테스트하지 않는다.

## 알려진 한계

- **실데이터 학습/평가 결과가 이 저장소에 없다.** 성능, 과적합 여부, persistence 대비 우위는 이 코드로 검증된 바 없고, 형제 저장소의 실험은 방향 edge가 없다고 말한다.
- 구형 체크포인트(`.pth` v1/v2)는 비호환이며 재학습이 필요하다.
- 웹 UI의 학습 요청은 미구현이다. 운영 DB는 SQLite 대신 PostgreSQL을 권장한다.
- 웹앱 기본 실시간 데이터는 yfinance(최근 730일)이며 학습용 Alpaca 데이터와 가격 기준이 다를 수 있다(`CHARTMODEL_DATA_SOURCE=alpaca`로 맞출 수 있음).
- 캘린더에 없는 임시 휴장·장전/장후 거래는 반영하지 않는다. 기본 `epoch=100`과 모델 크기는 실데이터에서 튜닝한 값이 아니다.
