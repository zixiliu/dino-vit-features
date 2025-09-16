#!/usr/bin/env python3
"""
Example script using the robust RGBD keypoint correspondence with improved validation.
This version addresses the issue of high similarity scores but incorrect correspondences.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from robust_rgbd_correspondence import (
    clear_gpu_memory,
    robust_rgbd_keypoint_correspondence_pipeline,
    RobustRGBDKeypointMatcher,
)


def run_robust_eraser_example():
    """
    Run the robust correspondence pipeline with your eraser images.
    """
    print("=== Robust RGBD Correspondence: Eraser Example ===")

    # Clear GPU memory first
    clear_gpu_memory()

    # Camera intrinsics (adjust these to match your actual camera)
    intrinsics = np.array(
        [
            [525.0, 0.0, 320.0],  # fx, 0, cx
            [0.0, 525.0, 240.0],  # 0, fy, cy
            [0.0, 0.0, 1.0],  # 0, 0, 1
        ]
    )

    # Source 3D keypoints (adjust these to match your actual scene)
    source_keypoints_3d = [
        np.array([-0.1, 0.02, 0.8]),  # Point 1
        np.array([-0.1, 0.1, 0.9]),  # Point 2
        np.array([0.0, -0.1, 0.7]),  # Point 3
    ]

    print(f"Using {len(source_keypoints_3d)} source keypoints")

    try:
        # Run the robust pipeline with better settings
        results = robust_rgbd_keypoint_correspondence_pipeline(
            source_rgb_path="images/eraser1.png",
            source_depth_path="images/eraser_depth1.png",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="images/eraser2.png",
            target_depth_path="images/eraser_depth2.png",
            intrinsics=intrinsics,
            depth_scale=1000.0,
            similarity_threshold=0.85,  # Higher threshold for quality
            use_ratio_test=True,  # Enable Lowe's ratio test
            use_spatial_validation=True,  # Enable spatial validation
            visualize=True,
            save_visualization="robust_eraser_correspondences.png",
            enable_memory_management=True,
        )

        print(f"\n🎯 Pipeline Results:")
        print(
            f"Valid correspondences: {results['valid_count']}/{results['total_count']}"
        )

        print(f"\n📊 Detailed Results:")
        for i, (src_3d, tgt_3d, sim, valid) in enumerate(
            zip(
                results["source_keypoints_3d"],
                results["target_keypoints_3d"],
                results["similarities"],
                results["validity_flags"],
            )
        ):
            status_icon = "✅" if valid else "❌"
            quality = "HIGH" if sim > 0.8 else "MEDIUM" if sim > 0.6 else "LOW"
            print(f"{status_icon} Point {i}: {src_3d} -> {tgt_3d}")
            print(f"   Similarity: {sim:.3f} ({quality} quality)")

        if "visualization" in results:
            plt.show()  # Display the visualization

        return results

    except Exception as e:
        print(f"❌ Error in robust correspondence: {e}")
        import traceback

        traceback.print_exc()
        return None


def debug_coordinate_conversion():
    """
    Debug the coordinate conversion to understand the mapping issues.
    """
    print("\n=== Debug: Coordinate Conversion ===")

    matcher = RobustRGBDKeypointMatcher(enable_memory_management=True)

    # Example 3D point
    test_3d_point = np.array([-0.1, 0.02, 0.8])
    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    # Convert 3D to 2D
    pixel_coords = matcher.points_3d_to_2d(
        np.array([test_3d_point]), intrinsics, depth_scale=1000.0
    )

    print(f"3D point: {test_3d_point}")
    print(f"Projected to 2D: {pixel_coords[0]}")

    # Try converting back
    u, v = pixel_coords[0]
    assumed_depth = 800  # mm (example depth)
    back_to_3d = matcher.pixel_to_3d(u, v, assumed_depth, intrinsics, 1000.0)

    print(f"Back to 3D (with depth {assumed_depth}mm): {back_to_3d}")

    matcher._cleanup_extractor()


def test_different_parameters():
    """
    Test different parameter settings to find the best configuration.
    """
    print("\n=== Testing Different Parameter Settings ===")

    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    source_keypoints_3d = [
        np.array([-0.1, 0.02, 0.8]),
        np.array([-0.1, 0.1, 0.9]),
    ]

    # Test different similarity thresholds
    thresholds = [0.7, 0.8, 0.85, 0.9]

    for threshold in thresholds:
        print(f"\n--- Testing similarity threshold: {threshold} ---")

        try:
            results = robust_rgbd_keypoint_correspondence_pipeline(
                source_rgb_path="images/eraser1.png",
                source_depth_path="images/eraser_depth1.png",
                source_keypoints_3d=source_keypoints_3d,
                target_rgb_path="images/eraser2.png",
                target_depth_path="images/eraser_depth2.png",
                intrinsics=intrinsics,
                depth_scale=1000.0,
                similarity_threshold=threshold,
                use_ratio_test=True,
                use_spatial_validation=True,
                visualize=False,  # Skip visualization for speed
                enable_memory_management=True,
            )

            valid_count = results["valid_count"]
            total_count = results["total_count"]
            avg_similarity = np.mean(
                [
                    s
                    for s, v in zip(results["similarities"], results["validity_flags"])
                    if v
                ]
            )

            print(f"  Valid: {valid_count}/{total_count}")
            if valid_count > 0:
                print(f"  Avg similarity of valid matches: {avg_similarity:.3f}")
            else:
                print(f"  No valid matches found")

        except Exception as e:
            print(f"  Error: {e}")


def analyze_feature_quality():
    """
    Analyze the quality of DINO features for your specific images.
    """
    print("\n=== Analyzing Feature Quality ===")

    matcher = RobustRGBDKeypointMatcher(enable_memory_management=True)

    # Extract features from the entire images to understand the feature space
    try:
        # You could extract features from patches around your keypoints and analyze
        # the feature distribution, but for now let's just test basic functionality

        test_keypoints = [(100, 100), (200, 200), (300, 150)]

        print("Extracting features from source image...")
        source_features = matcher.extract_descriptors_at_keypoints(
            "images/eraser1.png", test_keypoints
        )

        print("Extracting features from target image...")
        target_features = matcher.extract_descriptors_at_keypoints(
            "images/eraser2.png", test_keypoints
        )

        # Compute similarities between same positions
        similarities = []
        for i in range(len(test_keypoints)):
            sim = torch.nn.functional.cosine_similarity(
                source_features[i : i + 1], target_features[i : i + 1]
            ).item()
            similarities.append(sim)
            print(f"Same position {test_keypoints[i]}: similarity = {sim:.3f}")

        avg_same_pos_sim = np.mean(similarities)
        print(f"Average similarity at same positions: {avg_same_pos_sim:.3f}")

        if avg_same_pos_sim < 0.7:
            print("⚠️  Low similarity at same positions suggests:")
            print("   - Images may have significant appearance changes")
            print("   - DINO features may not be suitable for this scene")
            print("   - Consider using different parameters or model")

    except Exception as e:
        print(f"Error in feature analysis: {e}")

    finally:
        matcher._cleanup_extractor()


if __name__ == "__main__":
    print("🔍 Robust RGBD Keypoint Correspondence Analysis")
    print("=" * 55)

    # Run the main robust example
    results = run_robust_eraser_example()

    # Debug coordinate conversion
    debug_coordinate_conversion()

    # Test different parameters
    test_different_parameters()

    # Analyze feature quality
    analyze_feature_quality()

    print("\n" + "=" * 55)
    print("🎯 Recommendations to improve correspondence quality:")
    print("1. Increase similarity_threshold (0.85-0.9) for stricter matching")
    print("2. Enable ratio_test=True to filter ambiguous matches")
    print("3. Verify your camera intrinsics are correct")
    print("4. Ensure depth images align with RGB images")
    print("5. Consider using multiple ViT layers or different facets")
    print("6. Try different DINO model variants (vits8 vs vits16)")
