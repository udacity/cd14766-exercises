#!/usr/bin/env python3
"""
Lesson 3: Prompt Optimization - Test Suite

Validates the prompt analyzer (prompt_analyzer.py) and the Gemini-based prompt
optimizer (vertex_optimizer.py). All Gemini calls (client.models.generate_content)
are mocked, so the suite runs without GCP credentials.

Usage:
    python test_optimization.py              # run all tests
    python test_optimization.py --todo 14    # run one TODO group
    python test_optimization.py --integration
    python test_optimization.py --verbose

Author: Noble Ackerson (Udacity)
"""
import os
import sys
import json
import argparse
import unittest
from unittest.mock import Mock, patch

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "starter"))
sys.path.insert(0, os.path.join(_HERE, "solution"))
sys.path.insert(0, _HERE)

try:
    from solution.prompt_analyzer import (
        PromptAnalyzer as SolutionAnalyzer,
        PromptAnalysis,
        PerformanceMetrics,
    )
    from solution.vertex_optimizer import (
        VertexPromptOptimizer as SolutionOptimizer,
        OptimizationResult,
        ComparisonAnalysis,
    )
    import solution.vertex_optimizer as svo  # patch target for genai.Client
    SOLUTIONS_AVAILABLE = True
except ImportError as e:  # pragma: no cover
    print(f"⚠️  Solution files not found: {e}")
    SOLUTIONS_AVAILABLE = False

PROJECT_ID = os.getenv("PROJECT_ID", "test-project")

SCENARIOS = [{
    "company_name": "TechFlow Solutions",
    "industry": "Software Technology",
    "market_focus": "enterprise workflow automation",
    "strategic_question": "Should we expand into SMB or focus on enterprise?",
    "additional_context": "Strong enterprise presence.",
    "expected_elements": ["market", "strategy"],
}]


def _resp(text):
    m = Mock()
    m.text = text
    return m


def _client_factory(text):
    """Return a factory that mints a fake genai client whose generate_content
    returns `text`. Used with patch(..., side_effect=...) so every genai.Client()
    (optimizer AND its internal analyzer) gets a working mock."""
    def _make(*args, **kwargs):
        c = Mock()
        c.models.generate_content.return_value = _resp(text)
        return c
    return _make


def _raising_client_factory():
    def _make(*args, **kwargs):
        c = Mock()
        c.models.generate_content.side_effect = RuntimeError("simulated API error")
        return c
    return _make


def _opt_json():
    return json.dumps({
        "optimized_prompt": "You are an expert business analyst. Be concise and data-driven.",
        "applied_guidelines": [
            {"guideline": "reduce_verbosity", "description": "trimmed redundancy", "impact": 0.4},
            {"guideline": "clarify", "description": "clearer instructions", "impact": 0.3},
        ],
    })


@unittest.skipUnless(SOLUTIONS_AVAILABLE, "Solution files required")
class TestTODO11PromptAnalysis(unittest.TestCase):
    """TODOs 1-3: prompt quality analysis and opportunity detection."""

    def test_quality_scoring(self):
        with patch.object(svo.genai, "Client", side_effect=_client_factory("x")):
            analyzer = SolutionAnalyzer(PROJECT_ID)
        good = analyzer.analyze_prompt_quality(
            "Role: You are a Senior Business Analyst with 15+ years of experience. "
            "Task: analyze markets using TAM/SAM/SOM frameworks. "
            "Structure: provide clear sections with quantitative metrics.",
            "persona",
        )
        poor = analyzer.analyze_prompt_quality("Maybe help with stuff perhaps.", "persona")
        self.assertIsInstance(good, PromptAnalysis)
        self.assertGreater(good.overall_score, poor.overall_score)
        self.assertGreater(good.word_count, 0)

    def test_baseline_and_opportunities(self):
        with patch.object(svo.genai, "Client", side_effect=_client_factory(
                "A thorough market analysis. First, the market. However, competition "
                "is rising. Therefore, we recommend a focused strategy.")):
            analyzer = SolutionAnalyzer(PROJECT_ID)
            perf = analyzer.measure_baseline_performance(
                "You are a business analyst.", SCENARIOS, num_runs=2)
        self.assertIsInstance(perf, PerformanceMetrics)
        self.assertGreaterEqual(perf.consistency_score, 0.0)
        self.assertLessEqual(perf.consistency_score, 1.0)
        analysis = analyzer.analyze_prompt_quality("You are an analyst.", "task")
        opportunities = analyzer.detect_optimization_opportunities(analysis, perf)
        self.assertIn("optimization_urgency", opportunities)


@unittest.skipUnless(SOLUTIONS_AVAILABLE, "Solution files required")
class TestTODO14VertexOptimizer(unittest.TestCase):
    """TODO 4: optimize a prompt via Gemini generate_content."""

    def test_optimize_prompt_success(self):
        with patch.object(svo.genai, "Client", side_effect=_client_factory(_opt_json())):
            optimizer = SolutionOptimizer(PROJECT_ID)
            result = optimizer.optimize_prompt(
                "You are a business analyst. Analyze this market opportunity.", "instructions")
        self.assertIsInstance(result, OptimizationResult)
        self.assertIsInstance(result.applied_guidelines, list)
        self.assertEqual(len(result.applied_guidelines), 2)
        self.assertIn("length_reduction", result.improvement_metrics)

    def test_optimize_prompt_failure_is_safe(self):
        """A failed optimization must return safe metrics (regression: KeyError 'length_reduction')."""
        with patch.object(svo.genai, "Client", side_effect=_raising_client_factory()):
            optimizer = SolutionOptimizer(PROJECT_ID)
            result = optimizer.optimize_prompt("You are an analyst.", "instructions")
        self.assertIsInstance(result, OptimizationResult)
        self.assertIn("length_reduction", result.improvement_metrics)
        self.assertEqual(result.improvement_metrics["length_reduction"], 0)


@unittest.skipUnless(SOLUTIONS_AVAILABLE, "Solution files required")
class TestTODO15SystematicOptimization(unittest.TestCase):
    """TODO 5: systematic multi-type optimization workflow."""

    def test_systematic_optimization(self):
        with patch.object(svo.genai, "Client", side_effect=_client_factory(_opt_json())):
            optimizer = SolutionOptimizer(PROJECT_ID)
            results = optimizer.systematic_optimization(
                "You are a business analyst.", SCENARIOS,
                optimization_types=["instructions", "both"])
        self.assertIsInstance(results, dict)
        self.assertEqual(set(results.keys()), {"instructions", "both"})
        for result in results.values():
            self.assertIsInstance(result, OptimizationResult)


@unittest.skipUnless(SOLUTIONS_AVAILABLE, "Solution files required")
class TestTODO16ResultsComparison(unittest.TestCase):
    """TODO 6: compare original vs. optimized prompt."""

    def test_compare_optimization_results(self):
        with patch.object(svo.genai, "Client", side_effect=_client_factory(
                "A detailed market and strategy analysis with a clear recommendation.")):
            optimizer = SolutionOptimizer(PROJECT_ID)
            comparison = optimizer.compare_optimization_results(
                "You are an analyst.",
                "You are a Senior Business Analyst. Provide concise, data-driven analysis.",
                SCENARIOS)
        self.assertIsInstance(comparison, ComparisonAnalysis)
        self.assertIn("quality_improvements", comparison.improvement_summary)
        self.assertIsInstance(comparison.recommendation_score, float)


@unittest.skipUnless(SOLUTIONS_AVAILABLE, "Solution files required")
class TestIntegrationWorkflow(unittest.TestCase):
    """End-to-end: optimize -> compare (Gemini mocked)."""

    def test_full_workflow(self):
        prompt = "You are a business analyst. Analyze market opportunities."
        with patch.object(svo.genai, "Client", side_effect=_client_factory(_opt_json())):
            optimizer = SolutionOptimizer(PROJECT_ID)
            result = optimizer.optimize_prompt(prompt, "instructions")
            comparison = optimizer.compare_optimization_results(
                prompt, result.optimized_prompt, SCENARIOS)
        self.assertIsInstance(result, OptimizationResult)
        self.assertIsInstance(comparison, ComparisonAnalysis)


_TODO_MAP = {
    11: TestTODO11PromptAnalysis,
    14: TestTODO14VertexOptimizer,
    15: TestTODO15SystematicOptimization,
    16: TestTODO16ResultsComparison,
}


def validate_environment():
    print("🔍 Environment")
    print(f"  PROJECT_ID: {os.getenv('PROJECT_ID', '(unset; using test-project)')}")
    print(f"  Solution files: {'available' if SOLUTIONS_AVAILABLE else 'MISSING'}")
    return SOLUTIONS_AVAILABLE


def _run(suite, verbose):
    return unittest.TextTestRunner(verbosity=2 if verbose else 1).run(suite).wasSuccessful()


def main():
    parser = argparse.ArgumentParser(description="Lesson 3: Prompt Optimization test suite")
    parser.add_argument("--todo", type=int, choices=sorted(_TODO_MAP))
    parser.add_argument("--integration", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("🧪 Lesson 3: Prompt Optimization Test Suite")
    print("=" * 50)
    if not validate_environment():
        sys.exit(1)

    loader = unittest.TestLoader()
    if args.todo:
        suite = loader.loadTestsFromTestCase(_TODO_MAP[args.todo])
    elif args.integration:
        suite = loader.loadTestsFromTestCase(TestIntegrationWorkflow)
    else:
        suite = unittest.TestSuite()
        for cls in list(_TODO_MAP.values()) + [TestIntegrationWorkflow]:
            suite.addTests(loader.loadTestsFromTestCase(cls))

    sys.exit(0 if _run(suite, args.verbose) else 1)


if __name__ == "__main__":
    main()
