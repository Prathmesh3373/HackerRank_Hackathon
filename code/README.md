# Claim Verification Agent System

This directory contains the codebase for the HackerRank Orchestrate (June 2026) Multi-Modal Evidence Review project.

## Overview

The system verifies insurance/damage claims for three categories of objects: **cars**, **laptops**, and **packages**. It determines if the submitted images support the customer's claim, contradict it, or if there is not enough information to make a decision.

The pipeline handles:
- Claim classification and validation.
- Schema alignment for evidence requirements, issues, objects, and parts.
- Resilient model calling with support for OpenRouter VLM APIs.
- A local deterministic review mapping fallback that operates without internet/API dependencies to avoid failures under rate limits during evaluation.

## File Structure

- `main.py`: The entry point for the prediction runner. Reads `dataset/claims.csv`, validates rows, applies review logic, and outputs `output.csv`.
- `evaluation/main.py`: The script to evaluate output schemas and print statistics on `dataset/sample_claims.csv`.
- `evaluation/evaluation_report.md`: Contains the strategy explanation and operational metrics (latency, cost, token usage, rate limits).

## Execution

### Generating Predictions
To generate the final predictions in the root `output.csv`:
```bash
python code/main.py
```

### Running Evaluation
To check the schema and metrics on the sample dataset:
```bash
python code/evaluation/main.py
```
