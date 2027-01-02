.PHONY: help verify test check-json check

help: ## Show available verification and engineering targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

verify: ## Run one-command cryptographic SHA-256 lock verification
	bash verify_locks.sh

test: ## Run zero-dependency Python integrity & hygiene test suite
	python3 -m unittest discover -s tests -v

check-json: ## Validate syntax of every JSON artifact in the repository
	python3 -c 'import json, pathlib; files=sorted(pathlib.Path(".").rglob("*.json")); [json.loads(f.read_text(encoding="utf-8")) for f in files]; print(f"JSON_OK: {len(files)} files parsed cleanly")'

check: verify check-json test ## Run all cryptographic, schema, and hygiene gates
	@echo "ALL ALSI PUBLIC REPOSITORY CHECKS PASSED."
