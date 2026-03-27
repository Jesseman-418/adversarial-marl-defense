.PHONY: install train evaluate clean help

PYTHON ?= python3
SAVE_DIR ?= results

help: ## Show this help message
	@echo "Adversarial MARL Defense — Available Commands"
	@echo "============================================="
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	$(PYTHON) -m pip install -r requirements.txt

train: ## Run adversarial training (use ARGS="" for extra flags)
	$(PYTHON) scripts/train.py --save-dir $(SAVE_DIR) $(ARGS)

evaluate: ## Run evaluation on trained model (use ARGS="" for extra flags)
	$(PYTHON) scripts/evaluate.py --sweep-epsilons --save-dir $(SAVE_DIR) $(ARGS)

train-quick: ## Quick training run (3 epochs, for testing)
	$(PYTHON) scripts/train.py --epochs 3 --save-dir $(SAVE_DIR)

train-full: ## Full training run (20 epochs, higher epsilon)
	$(PYTHON) scripts/train.py --epochs 20 --epsilon 0.1 --save-dir $(SAVE_DIR)

clean: ## Remove generated files and caches
	rm -rf __pycache__ src/__pycache__ src/**/__pycache__
	rm -rf results/*.png results/*.csv
	rm -rf *.egg-info dist build
	rm -rf .pytest_cache
	find . -name "*.pyc" -delete
	@echo "Cleaned."
