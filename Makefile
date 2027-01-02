.PHONY: help verify verify-certs test check-json check

help: ## Show available verification and engineering targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

verify: ## Run one-command cryptographic SHA-256 lock verification
	bash verify_locks.sh

verify-certs: ## Verify pinned Ed25519 digital signatures (cryptography + OpenSSL) on all certificates
	python3 verify_cert.py --all
	python3 verify_cert.py --all --force-openssl

test: ## Run zero-dependency Python integrity, signature, TSR & hygiene test suite
	python3 -m unittest discover -s tests -v

check-json: ## Validate syntax of every JSON artifact in the repository
	python3 -c 'import json, pathlib; files=sorted(pathlib.Path(".").rglob("*.json")); [json.loads(f.read_text(encoding="utf-8")) for f in files]; print(f"JSON_OK: {len(files)} files parsed cleanly")'

check: verify verify-certs check-json test ## Run all cryptographic, Ed25519, schema, and hygiene gates
	@echo "ALL ALSI PUBLIC REPOSITORY CHECKS PASSED."
