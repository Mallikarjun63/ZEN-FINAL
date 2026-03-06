"""
tests/test_content_classifier.py
─────────────────────────────────
Tests for the intelligence/content_classifier module.
"""
import pytest
from intelligence.content_classifier import (
    classify_content,
    classify_content_detailed,
    classify_results,
    detect_language,
)


class TestClassifyContent:
    """Tests for classify_content() — three-way: information/opinion/problem."""

    def test_information_how_to(self):
        assert classify_content("Steps to apply for PAN card online through the NSDL portal.") == "information"

    def test_information_guide(self):
        assert classify_content("Complete guide to passport renewal. Documents required: form, photos, address proof.") == "information"

    def test_problem_complaint(self):
        assert classify_content("I have been waiting for 3 months and still no response from the passport office!") == "problem"

    def test_problem_not_working(self):
        assert classify_content("Aadhaar portal is not working since yesterday. Unable to access.") == "problem"

    def test_problem_scam(self):
        assert classify_content("Scam website claiming to issue PAN cards. They cheated me.") == "problem"

    def test_problem_delayed(self):
        assert classify_content("My passport application has been delayed for months. Rejected twice. Worst experience.") == "problem"

    def test_empty_string(self):
        assert classify_content("") == "information"

    def test_neutral_text(self):
        assert classify_content("The weather is nice today.") == "information"

    # ── Negation awareness ──
    def test_no_issues(self):
        assert classify_content("No issues at all, the process was smooth and easy.") == "information"

    def test_no_problems_reported(self):
        assert classify_content("No problems reported with the new portal. It works great.") == "information"

    # ── Opinion detection ──
    def test_opinion_i_think(self):
        assert classify_content("I think the new government portal is much better than the old one.") == "opinion"

    def test_opinion_recommend(self):
        assert classify_content("I would recommend applying online, personally I found it easier.") == "opinion"

    def test_opinion_review(self):
        assert classify_content("Honest review: the process is decent but they should improve the website.") == "opinion"

    def test_opinion_experience(self):
        assert classify_content("In my experience, the CSC center was better than applying online.") == "opinion"

    def test_opinion_suggest(self):
        assert classify_content("I suggest everyone should keep extra copies. Based on my experience it helps.") == "opinion"

    def test_opinion_my_take(self):
        assert classify_content("My take on this: definitely worth trying the online process, it's faster.") == "opinion"


class TestProblemCategories:
    """Tests for problem sub-categorization."""

    def test_complaint_category(self):
        detail = classify_content_detailed("Terrible service. Worst experience of my life.")
        assert detail["content_type"] == "problem"
        assert detail["problem_category"] == "complaint"

    def test_issue_category(self):
        detail = classify_content_detailed("Website crashed and not working. Payment failed error.")
        assert detail["content_type"] == "problem"
        assert detail["problem_category"] == "issue"

    def test_grievance_category(self):
        detail = classify_content_detailed("Officer asked for bribe. This is corruption and harassment.")
        assert detail["content_type"] == "problem"
        assert detail["problem_category"] == "grievance"

    def test_help_needed_category(self):
        detail = classify_content_detailed("Please help me, facing problem with Aadhaar update. How to fix?")
        assert detail["content_type"] == "problem"
        assert detail["problem_category"] == "help_needed"

    def test_information_no_category(self):
        detail = classify_content_detailed("Step by step guide to apply for PAN card online.")
        assert detail["content_type"] == "information"
        assert "problem_category" not in detail

    def test_opinion_no_category(self):
        detail = classify_content_detailed("I think the government should improve their websites.")
        assert detail["content_type"] == "opinion"
        assert "problem_category" not in detail


class TestLanguageDetection:
    """Tests for detect_language()."""

    def test_english_detection(self):
        lang = detect_language("How to apply for a passport in India step by step guide")
        assert lang["lang_code"] == "en"
        assert lang["lang_name"] == "English"

    def test_short_text_defaults_english(self):
        lang = detect_language("Hello")
        assert lang["lang_code"] == "en"

    def test_empty_defaults_english(self):
        lang = detect_language("")
        assert lang["lang_code"] == "en"

    def test_detailed_includes_language(self):
        detail = classify_content_detailed("Steps to apply for voter ID card online at NVSP portal")
        assert "lang_code" in detail
        assert "lang_name" in detail
        assert detail["lang_code"] == "en"


class TestClassifyResults:
    """Tests for classify_results() — now returns 3 lists with language labels."""

    def test_split_results(self):
        results = [
            {"title": "Guide", "text": "Steps to apply for passport online through the portal."},
            {"title": "Complaint", "text": "Not working! Unable to access. Still waiting frustrated!"},
            {"title": "Review", "text": "I think the process is better now. I would recommend online."},
        ]
        info, opinions, problems = classify_results(results)

        assert len(info) == 1
        assert len(problems) == 1
        assert len(opinions) == 1

    def test_results_have_language(self):
        results = [{"title": "Guide", "text": "Steps to complete the online registration process."}]
        info, opinions, problems = classify_results(results)
        assert len(info) == 1
        assert "lang_code" in info[0]
        assert "lang_name" in info[0]

    def test_empty_list(self):
        info, opinions, problems = classify_results([])
        assert info == []
        assert opinions == []
        assert problems == []
