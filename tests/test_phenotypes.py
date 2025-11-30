"""
Phenotype tests.

Tests psychiatric phenotype presets for correct parameter configuration.
"""

from __future__ import annotations

import pytest

from mdg.phenotypes import (
    PhenotypeSeverity,
    PsychiatricPhenotype,
    ADHDProfile,
    DepressionProfile,
    AnxietyProfile,
)
from mdg.core.parameters import TransitionParameters, LearningParameters


# =============================================================================
# Base Phenotype Tests
# =============================================================================


class TestPhenotypeSeverity:
    """Tests for PhenotypeSeverity enum."""

    def test_severity_values(self) -> None:
        """Should have correct severity values."""
        assert PhenotypeSeverity.MILD.value == "mild"
        assert PhenotypeSeverity.MODERATE.value == "moderate"
        assert PhenotypeSeverity.SEVERE.value == "severe"


# =============================================================================
# ADHD Profile Tests
# =============================================================================


class TestADHDProfile:
    """Tests for ADHD phenotype."""

    def test_create_default_profile(self) -> None:
        """Should create profile with default moderate severity."""
        profile = ADHDProfile()
        assert profile.severity == PhenotypeSeverity.MODERATE

    def test_create_with_severity(self) -> None:
        """Should create profile with specified severity."""
        profile = ADHDProfile(severity=PhenotypeSeverity.SEVERE)
        assert profile.severity == PhenotypeSeverity.SEVERE

    def test_description(self) -> None:
        """Should have correct description."""
        profile = ADHDProfile()
        desc = profile.description
        
        assert desc.abbreviation == "ADHD"
        assert "Attention-Deficit" in desc.name
        assert len(desc.key_features) > 0
        assert len(desc.citations) > 0

    def test_transition_parameters(self) -> None:
        """Should return valid transition parameters."""
        profile = ADHDProfile()
        params = profile.get_transition_parameters()
        
        assert isinstance(params, TransitionParameters)
        # ADHD: lower discount factor (more impulsive)
        assert params.discount_factor < 0.9
        # ADHD: higher hyperbolic k (steeper discounting)
        assert params.hyperbolic_k > 0.05

    def test_learning_parameters(self) -> None:
        """Should return valid learning parameters."""
        profile = ADHDProfile()
        params = profile.get_learning_parameters()
        
        assert isinstance(params, LearningParameters)
        # ADHD: asymmetric learning (α+ > α-)
        assert params.learning_rate_positive > params.learning_rate_negative

    def test_severity_affects_discount_factor(self) -> None:
        """More severe ADHD should have lower discount factor."""
        mild = ADHDProfile(severity=PhenotypeSeverity.MILD)
        moderate = ADHDProfile(severity=PhenotypeSeverity.MODERATE)
        severe = ADHDProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = more impulsive = lower discount
        assert severe.get_transition_parameters().discount_factor < \
               moderate.get_transition_parameters().discount_factor < \
               mild.get_transition_parameters().discount_factor

    def test_severity_affects_hyperbolic_k(self) -> None:
        """More severe ADHD should have higher hyperbolic k."""
        mild = ADHDProfile(severity=PhenotypeSeverity.MILD)
        moderate = ADHDProfile(severity=PhenotypeSeverity.MODERATE)
        severe = ADHDProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = steeper discounting = higher k
        assert severe.get_transition_parameters().hyperbolic_k > \
               moderate.get_transition_parameters().hyperbolic_k > \
               mild.get_transition_parameters().hyperbolic_k

    def test_to_dict(self) -> None:
        """Should serialize to dictionary."""
        profile = ADHDProfile(severity=PhenotypeSeverity.MODERATE)
        data = profile.to_dict()
        
        assert data["phenotype"] == "ADHD"
        assert data["severity"] == "moderate"
        assert "transition_parameters" in data
        assert "learning_parameters" in data

    def test_repr(self) -> None:
        """Should have readable repr."""
        profile = ADHDProfile(severity=PhenotypeSeverity.SEVERE)
        assert "ADHD" in repr(profile)
        assert "severe" in repr(profile)


# =============================================================================
# Depression Profile Tests
# =============================================================================


class TestDepressionProfile:
    """Tests for Depression phenotype."""

    def test_create_default_profile(self) -> None:
        """Should create profile with default moderate severity."""
        profile = DepressionProfile()
        assert profile.severity == PhenotypeSeverity.MODERATE

    def test_description(self) -> None:
        """Should have correct description."""
        profile = DepressionProfile()
        desc = profile.description
        
        assert desc.abbreviation == "MDD"
        assert "Depressive" in desc.name
        assert len(desc.key_features) > 0

    def test_transition_parameters(self) -> None:
        """Should return valid transition parameters."""
        profile = DepressionProfile()
        params = profile.get_transition_parameters()
        
        assert isinstance(params, TransitionParameters)
        # Depression: reduced reward sensitivity (anhedonia)
        assert params.reward_sensitivity < 1.0
        # Depression: increased effort sensitivity
        assert params.effort_sensitivity > 1.0

    def test_learning_parameters(self) -> None:
        """Should return valid learning parameters."""
        profile = DepressionProfile()
        params = profile.get_learning_parameters()
        
        assert isinstance(params, LearningParameters)
        # Depression: pessimistic learning (α- > α+)
        assert params.learning_rate_negative > params.learning_rate_positive

    def test_severity_affects_reward_sensitivity(self) -> None:
        """More severe depression should have lower reward sensitivity."""
        mild = DepressionProfile(severity=PhenotypeSeverity.MILD)
        moderate = DepressionProfile(severity=PhenotypeSeverity.MODERATE)
        severe = DepressionProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = more anhedonia = lower reward sensitivity
        assert severe.get_transition_parameters().reward_sensitivity < \
               moderate.get_transition_parameters().reward_sensitivity < \
               mild.get_transition_parameters().reward_sensitivity

    def test_severity_affects_effort_sensitivity(self) -> None:
        """More severe depression should have higher effort sensitivity."""
        mild = DepressionProfile(severity=PhenotypeSeverity.MILD)
        moderate = DepressionProfile(severity=PhenotypeSeverity.MODERATE)
        severe = DepressionProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = more psychomotor slowing = higher effort sensitivity
        assert severe.get_transition_parameters().effort_sensitivity > \
               moderate.get_transition_parameters().effort_sensitivity > \
               mild.get_transition_parameters().effort_sensitivity


# =============================================================================
# Anxiety Profile Tests
# =============================================================================


class TestAnxietyProfile:
    """Tests for Anxiety phenotype."""

    def test_create_default_profile(self) -> None:
        """Should create profile with default moderate severity."""
        profile = AnxietyProfile()
        assert profile.severity == PhenotypeSeverity.MODERATE

    def test_description(self) -> None:
        """Should have correct description."""
        profile = AnxietyProfile()
        desc = profile.description
        
        assert desc.abbreviation == "GAD"
        assert "Anxiety" in desc.name
        assert len(desc.key_features) > 0

    def test_transition_parameters(self) -> None:
        """Should return valid transition parameters."""
        profile = AnxietyProfile()
        params = profile.get_transition_parameters()
        
        assert isinstance(params, TransitionParameters)
        # Anxiety: high effort sensitivity (threat avoidance)
        assert params.effort_sensitivity > 1.0
        # Anxiety: high inverse temperature (deterministic avoidance)
        assert params.inverse_temperature > 3.0
        # Anxiety: high uncertainty aversion
        assert params.uncertainty_aversion > 0.5

    def test_learning_parameters(self) -> None:
        """Should return valid learning parameters."""
        profile = AnxietyProfile()
        params = profile.get_learning_parameters()
        
        assert isinstance(params, LearningParameters)
        # Anxiety: impaired safety learning (α- > α+)
        assert params.learning_rate_negative > params.learning_rate_positive

    def test_severity_affects_effort_sensitivity(self) -> None:
        """More severe anxiety should have higher effort sensitivity."""
        mild = AnxietyProfile(severity=PhenotypeSeverity.MILD)
        moderate = AnxietyProfile(severity=PhenotypeSeverity.MODERATE)
        severe = AnxietyProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = more threat sensitivity
        assert severe.get_transition_parameters().effort_sensitivity > \
               moderate.get_transition_parameters().effort_sensitivity > \
               mild.get_transition_parameters().effort_sensitivity

    def test_severity_affects_inverse_temperature(self) -> None:
        """More severe anxiety should have higher inverse temperature."""
        mild = AnxietyProfile(severity=PhenotypeSeverity.MILD)
        moderate = AnxietyProfile(severity=PhenotypeSeverity.MODERATE)
        severe = AnxietyProfile(severity=PhenotypeSeverity.SEVERE)
        
        # More severe = more deterministic avoidance
        assert severe.get_transition_parameters().inverse_temperature > \
               moderate.get_transition_parameters().inverse_temperature > \
               mild.get_transition_parameters().inverse_temperature


# =============================================================================
# Cross-Phenotype Comparison Tests
# =============================================================================


class TestPhenotypeComparisons:
    """Tests comparing different phenotypes."""

    def test_adhd_vs_depression_discount_factor(self) -> None:
        """ADHD should have lower discount factor than Depression."""
        adhd = ADHDProfile()
        depression = DepressionProfile()
        
        # ADHD is more impulsive
        assert adhd.get_transition_parameters().discount_factor < \
               depression.get_transition_parameters().discount_factor

    def test_adhd_vs_depression_learning_asymmetry(self) -> None:
        """ADHD and Depression should have opposite learning asymmetries."""
        adhd = ADHDProfile()
        depression = DepressionProfile()
        
        adhd_lr = adhd.get_learning_parameters()
        dep_lr = depression.get_learning_parameters()
        
        # ADHD: learns more from positive
        assert adhd_lr.learning_rate_positive > adhd_lr.learning_rate_negative
        
        # Depression: learns more from negative
        assert dep_lr.learning_rate_negative > dep_lr.learning_rate_positive

    def test_anxiety_has_highest_inverse_temperature(self) -> None:
        """Anxiety should have highest inverse temperature (most avoidant)."""
        adhd = ADHDProfile()
        depression = DepressionProfile()
        anxiety = AnxietyProfile()
        
        assert anxiety.get_transition_parameters().inverse_temperature > \
               adhd.get_transition_parameters().inverse_temperature
        assert anxiety.get_transition_parameters().inverse_temperature > \
               depression.get_transition_parameters().inverse_temperature

    def test_all_phenotypes_produce_valid_parameters(self) -> None:
        """All phenotypes should produce valid parameters at all severities."""
        phenotypes = [ADHDProfile, DepressionProfile, AnxietyProfile]
        severities = [PhenotypeSeverity.MILD, PhenotypeSeverity.MODERATE, PhenotypeSeverity.SEVERE]
        
        for PhenotypeClass in phenotypes:
            for severity in severities:
                profile = PhenotypeClass(severity=severity)
                
                # Should not raise
                trans = profile.get_transition_parameters()
                learn = profile.get_learning_parameters()
                
                # Basic sanity checks
                assert trans.discount_factor > 0
                assert trans.discount_factor <= 1
                assert trans.inverse_temperature > 0
                assert learn.learning_rate_positive >= 0
                assert learn.learning_rate_negative >= 0


# =============================================================================
# Graph Parameters Integration Tests
# =============================================================================


class TestGraphParametersIntegration:
    """Tests for phenotype integration with GraphParameters."""

    def test_get_graph_parameters(self) -> None:
        """Should return combined graph parameters."""
        from mdg.core.parameters import GraphParameters
        
        profile = ADHDProfile()
        params = profile.get_graph_parameters()
        
        assert isinstance(params, GraphParameters)
        assert params.transition == profile.get_transition_parameters()
        assert params.learning == profile.get_learning_parameters()

    def test_graph_parameters_from_phenotype(self) -> None:
        """Should create GraphParameters from phenotype."""
        from mdg.core.parameters import GraphParameters
        
        profile = DepressionProfile(severity=PhenotypeSeverity.SEVERE)
        params = GraphParameters.from_phenotype(profile)
        
        assert isinstance(params, GraphParameters)
        assert params.transition.reward_sensitivity < 1.0  # Depression anhedonia
