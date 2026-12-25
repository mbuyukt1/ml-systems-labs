Machine Learning Systems Engineering — Coursework Portfolio

Student: Miray Büyüktepe

Student ID: 73681

Curriculum Textbook: Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems.

Environment Specification: Python 3.11.8 (Pinned Stack)

Portfolio Organization

This repository implements laboratory assignments from Lab 01 through Lab 09 following the standardized structural specification:

ml-systems-labs/
├── README.md
├── requirements.txt
├── .gitignore
├── lab01/  # Environment and First System Measurements
├── lab02/  # A Neural Network from Scratch
├── lab03/  # Architectures and Their Costs
├── lab04/  # Data Pipeline and Quality Engineering
├── lab05/  # Frameworks and Automatic Differentiation
├── lab06/  # Training Pipelines and Project Proposal
├── lab07/  # Compression: Pruning and Distillation
├── lab08/  # Quantization and Export
├── lab09/  # Benchmarking and Acceleration Concepts
├── lab10/ # Deployment, Load Testing, CI/CD, and Drift Monitoring
└── project/ # Individual Project Deliverables


Each lab contains its report, source code, and supporting results.

Note: The standalone one-page Individual Project Proposal PDF is submitted separately outside the Lab 06 ZIP archive.

Laboratory Modules

Module

Title

Reddi Textbook

Delivered Evidence

Status

Lab 01

Environment and First System Measurements

Ch. 1, 2, 12

Pinned versions, latency distributions, RSS memory, edge/TinyML budget matrix

Verified

Lab 02

A Neural Network from Scratch

Ch. 3

Matrix calculus chain rule, 10/10 gradient verification, GEMM profiling

Verified

Lab 03

Architectures and Their Costs

Ch. 4

PyTorch MLP, CNN, Attention; hand FLOPs vs thop, Pareto trade-off curves

Verified

Lab 04

Data Pipeline and Quality Engineering

Ch. 5, 6

OpenML Adult dataset, zero-leakage preprocessing, feature synthesis, duplicate audit

Verified

Lab 05

Frameworks and Automatic Differentiation

Ch. 7

Scalar autograd engine, gradient verification, make_moons benchmark, TorchScript & strides analysis

Verified

Lab 06

Training Pipelines and Project Proposal

Ch. 5, 8, 13

YAML-driven pipeline, MLflow tracking, profiling, scaling/scheduler studies, INT8 CNN benchmark & 1-page proposal

Verified

Lab 07

Compression: Pruning and Distillation

Ch. 9, 10

Global/layer-wise/structured pruning, dense vs. sparse analysis, distillation (T=4, alpha=0.5), Ch. 9 summary

In Progress

Lab 08

Quantization and Export

Ch. 10

Manual 8/4/2-bit quantization, dynamic/static INT8 quantization, ONNX export & runtime check, variant table

In Progress

Lab 09

Benchmarking and Acceleration Concepts

Ch. 11, 12, 18

Pre-measurement protocol, p50/p95/p99 latency, batch & thread scaling, roofline, CodeCarbon, PyTorch vs. ONNX

In Progress

Lab 10

Deployment, Load Testing, CI/CD, and Drift Monitoring

Ch. 15, 16, 17, 19

FastAPI service (/health, /predict, 400 validation, logs/requests.jsonl), 8 pytest tests (regression accuracy 0.9130 vs. threshold 0.8910), Locust load tests (1, 10, 50, 100 users), GitHub Actions CI, and drift monitoring (KS + PSI)

Completed

Execution Guide

git clone https://github.com/mbuyukt1/ml-systems-labs.git
cd ml-systems-labs
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
