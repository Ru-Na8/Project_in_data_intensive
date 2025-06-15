#!/usr/bin/env python3
"""
Test runner for all service unit tests.
"""

import unittest
import sys
import os
from pathlib import Path

# Add the src directory to the Python path
current_dir = Path(__file__).parent
src_dir = current_dir.parent.parent / "src"
sys.path.insert(0, str(src_dir))

from tests.unit.services.TestKeypointStorageService import TestKeypointStorageService
from tests.unit.services.TestSquatFeedbackService import TestSquatFeedbackService
from tests.unit.services.TestSquatFormClassificationService import TestSquatFormClassificationService
from tests.unit.services.TestSquatPerformanceScoringService import TestSquatPerformanceScoringService
from tests.unit.services.TestFeatureEngineeringService import TestFeatureEngineeringService
from tests.unit.services.TestPoseOrchestratorService import TestPoseOrchestratorService
from tests.unit.services.TestPose2Dto3DService import TestPose2Dto3DService


def create_test_suite():
    """Create a test suite with all service tests"""
    suite = unittest.TestSuite()
    # Add all test classes
    test_classes = [
        TestKeypointStorageService,
        TestSquatFeedbackService,
        TestSquatFormClassificationService,
        TestSquatPerformanceScoringService,
        TestFeatureEngineeringService,
        TestPoseOrchestratorService,
        TestPose2Dto3DService,
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    return suite


def run_individual_test_class(test_class_name):
    """Run tests for a specific test class"""
    test_classes = {
        'KeypointStorageService': TestKeypointStorageService,
        'SquatFeedbackService': TestSquatFeedbackService,
        'SquatFormClassificationService': TestSquatFormClassificationService,
        'SquatPerformanceScoringService': TestSquatPerformanceScoringService,
        'FeatureEngineeringService': TestFeatureEngineeringService,
        'PoseOrchestratorService': TestPoseOrchestratorService,
        'Pose2Dto3DService': TestPose2Dto3DService,
    }
    
    if test_class_name not in test_classes:
        print(f"Unknown test class: {test_class_name}")
        print(f"Available test classes: {', '.join(test_classes.keys())}")
        return False
    
    suite = unittest.TestSuite()
    tests = unittest.TestLoader().loadTestsFromTestCase(test_classes[test_class_name])
    suite.addTests(tests)
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


def main():
    """Main function to run tests"""
    print("=" * 70)
    print("Service Unit Tests Runner")
    print("=" * 70)
    
    if len(sys.argv) > 1:
        # Run specific test class
        test_class_name = sys.argv[1]
        print(f"Running tests for: {test_class_name}")
        print("-" * 50)
        success = run_individual_test_class(test_class_name)
    else:
        # Run all tests
        print("Running all service unit tests...")
        print("-" * 50)
        
        suite = create_test_suite()
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        success = result.wasSuccessful()
    
    print("-" * 50)
    if success:
        print("✅ All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
