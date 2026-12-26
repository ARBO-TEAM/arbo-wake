PY := .venv/Scripts/python.exe
MODEL ?= hai_arbo_tcn_gn.onnx
THRESHOLD ?= 0.5
NEARMISS ?= 0.15
COOLDOWN ?= 2.5
GAIN ?= 3
COUNT ?= 10
DEVICE ?=
DEV_FLAG := $(if $(DEVICE),--device $(DEVICE),)

.PHONY: install run run-fast run-strict run-fixed run-silent record-pos record-neg record-bg devices stats

install:
	uv venv .venv
	uv pip install --python $(PY) -r requirements.txt

run:
	$(PY) wake_listen.py --model $(MODEL) --agc --threshold $(THRESHOLD) --nearmiss $(NEARMISS) --cooldown $(COOLDOWN) $(DEV_FLAG)

run-fast:
	$(PY) wake_listen.py --model $(MODEL) --agc --threshold 0.35 --nearmiss 0.12 --cooldown $(COOLDOWN) $(DEV_FLAG)

run-strict:
	$(PY) wake_listen.py --model $(MODEL) --agc --threshold 0.65 --nearmiss 0.20 --cooldown $(COOLDOWN) $(DEV_FLAG)

run-fixed:
	$(PY) wake_listen.py --model $(MODEL) --gain $(GAIN) --threshold $(THRESHOLD) --nearmiss $(NEARMISS) --cooldown $(COOLDOWN) $(DEV_FLAG)

run-silent:
	$(PY) wake_listen.py --model $(MODEL) --agc --threshold $(THRESHOLD) --nearmiss $(NEARMISS) --cooldown $(COOLDOWN) --no-reply $(DEV_FLAG)

record-pos:
	$(PY) record_clips.py --label pos --count $(COUNT) $(DEV_FLAG)

record-neg:
	$(PY) record_clips.py --label neg --count $(COUNT) $(DEV_FLAG)

record-bg:
	$(PY) record_clips.py --label bg --count $(COUNT) $(DEV_FLAG)

devices:
	$(PY) wake_listen.py --list-devices

stats:
	$(PY) -c "from pathlib import Path; [print(d, ':', len(list(Path(d).glob('*.wav'))), 'wav') for d in ('recordings/detected','recordings/nearmiss','recordings/manual_pos','recordings/manual_neg','recordings/manual_bg')]"
