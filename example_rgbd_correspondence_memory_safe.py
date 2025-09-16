#!/usr/bin/env python3
"""
Memory-safe example script for RGBD keypoint correspondence.
This version prevents GPU memory accumulation and can be run multiple times without issues.

This script shows how to:
1. Input 3D keypoints from an RGBD image
2. Extract descriptors for those keypoints
3. Find corresponding descriptors in a new RGBD image
4. Get the corresponding 3D keypoints
"""

import gc
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from rgbd_keypoint_correspondence_memory_safe import (
    clear_gpu_memory,
    print_gpu_memory_usage,
    rgbd_keypoint_correspondence_pipeline_memory_safe,
    RGBDKeypointMatcherMemorySafe,
)


def example_manual_usage_memory_safe():
    """
    Memory-safe example showing manual step-by-step usage.
    """
    print("=== Memory-Safe Manual Usage Example ===")
    print_gpu_memory_usage("Initial: ")

    matcher = None
    try:
        # Initialize the matcher with memory management enabled
        matcher = RGBDKeypointMatcherMemorySafe(
            model_type="dino_vits8",
            stride=4,
            load_size=224,
            layer=9,
            facet="key",
            bin=True,
            enable_memory_management=True,
        )

        # Example camera intrinsics (replace with your actual camera parameters)
        intrinsics = np.array(
            [
                [525.0, 0.0, 320.0],  # fx, 0, cx
                [0.0, 525.0, 240.0],  # 0, fy, cy
                [0.0, 0.0, 1.0],  # 0, 0, 1
            ]
        )

        # Step 1: Define your 3D keypoints from the source RGBD image
        source_keypoints_3d = [
            np.array([0.1, 0.2, 0.8]),  # 3D point 1 in meters
            np.array([-0.1, 0.1, 0.9]),  # 3D point 2 in meters
            np.array([0.0, -0.1, 0.7]),  # 3D point 3 in meters
            np.array([0.15, -0.05, 0.85]),  # 3D point 4 in meters
        ]

        print(f"Source 3D keypoints: {len(source_keypoints_3d)} points")
        for i, kp in enumerate(source_keypoints_3d):
            print(f"  Point {i}: [{kp[0]:.3f}, {kp[1]:.3f}, {kp[2]:.3f}]")

        # Step 2: Convert 3D keypoints to 2D pixel coordinates
        source_keypoints_2d = matcher.points_3d_to_2d(
            np.array(source_keypoints_3d),
            intrinsics,
            depth_scale=1000.0,  # Convert from mm to m
        )

        print(f"\nCorresponding 2D pixel coordinates:")
        for i, (u, v) in enumerate(source_keypoints_2d):
            print(f"  Point {i}: pixel ({u}, {v})")

        # Step 3: Extract descriptors at these keypoints
        source_rgb_path = "images/eraser1.png"  # Use existing example image

        try:
            print("\nExtracting descriptors...")
            source_descriptors = matcher.extract_descriptors_at_keypoints(
                source_rgb_path, source_keypoints_2d
            )
            print(f"Extracted descriptors shape: {source_descriptors.shape}")
            print(f"Descriptor dimension: {source_descriptors.shape[1]}")

            print_gpu_memory_usage("After descriptor extraction: ")

        except Exception as e:
            print(f"Error extracting descriptors: {e}")
            print("Make sure your image paths are correct!")
            return

        # Step 4: Find correspondences in target image
        target_rgb_path = "images/eraser2.png"  # Use existing example image

        # Create dummy depth image for demonstration
        dummy_depth = np.random.randint(
            500, 1500, size=(480, 640)
        )  # Random depth in mm

        try:
            print("\nFinding correspondences...")
            target_keypoints_3d, similarities, target_descriptors = (
                matcher.find_corresponding_keypoints(
                    source_descriptors,
                    target_rgb_path,
                    dummy_depth,
                    intrinsics,
                    similarity_threshold=0.5,  # Lower threshold for demo
                    depth_scale=1000.0,
                )
            )

            print(f"Found {len(target_keypoints_3d)} corresponding points:")
            for i, (tgt_3d, sim) in enumerate(zip(target_keypoints_3d, similarities)):
                print(
                    f"  Point {i}: [{tgt_3d[0]:.3f}, {tgt_3d[1]:.3f}, {tgt_3d[2]:.3f}] (sim: {sim:.3f})"
                )

            print_gpu_memory_usage("After correspondence finding: ")

        except Exception as e:
            print(f"Error finding correspondences: {e}")

    finally:
        # Explicit cleanup
        if matcher is not None:
            matcher._cleanup_extractor()
        clear_gpu_memory()
        print_gpu_memory_usage("After cleanup: ")
    
    print("Manual example completed.")
    


def example_pipeline_usage_memory_safe():
    """
    Memory-safe example showing usage of the complete pipeline function.
    """
    print("\n=== Memory-Safe Pipeline Usage Example ===")
    print_gpu_memory_usage("Pipeline start: ")

    # Camera intrinsics
    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])
    
    # Source 3D keypoints
    source_keypoints_3d = [
        np.array([-0.1, 0.02, 0.8]),
        np.array([-0.1, 0.1, 0.9]),
        np.array([0.0, -0.1, 0.7]),
    ]

    # # Create dummy depth files for demonstration
    # dummy_source_depth = np.random.randint(500, 1500, size=(480, 640))
    # dummy_target_depth = np.random.randint(500, 1500, size=(480, 640))

    # np.save("dummy_source_depth_safe.npy", dummy_source_depth)
    # np.save("dummy_target_depth_safe.npy", dummy_target_depth)

    try:
        # Run the memory-safe pipeline
        results = rgbd_keypoint_correspondence_pipeline_memory_safe(
            source_rgb_path="images/eraser1.png",
            source_depth_path="images/eraser_depth1.png",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="images/eraser2.png",
            target_depth_path="images/eraser_depth2.png",
            intrinsics=intrinsics,
            depth_scale=1000.0,
            similarity_threshold=0.7,
            visualize=True,
            save_visualization="memory_safe_demo.png",
            enable_memory_management=True,
        )

        print("Pipeline completed successfully!")
        print(f"Results contain keys: {list(results.keys())}")

        # Display results
        print("\nCorrespondence Results:")
        for i, (src_3d, tgt_3d, sim) in enumerate(
            zip(
                results["source_keypoints_3d"],
                results["target_keypoints_3d"],
                results["similarities"],
            )
        ):
            print(f"  {i}: {src_3d} -> {tgt_3d} (similarity: {sim:.3f})")

        if "visualization" in results:
            plt.show()  # Display the visualization

        print_gpu_memory_usage("Pipeline end: ")

    except Exception as e:
        print(f"Pipeline error: {e}")
        import traceback

        traceback.print_exc()

    finally:
        # Cleanup files
        for f in ["dummy_source_depth_safe.npy", "dummy_target_depth_safe.npy"]:
            try:
                os.remove(f)
            except:
                pass


def create_synthetic_rgbd_example_memory_safe():
    """
    Memory-safe synthetic example with generated RGBD data for testing.
    """
    print("\n=== Memory-Safe Synthetic RGBD Example ===")
    print_gpu_memory_usage("Synthetic start: ")

    # Create synthetic RGB images
    height, width = 240, 320

    # Source image with some pattern
    source_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    source_rgb[60:180, 80:240] = [255, 0, 0]  # Red rectangle
    source_rgb[100:140, 120:200] = [0, 255, 0]  # Green rectangle inside

    # Target image with slightly different pattern
    target_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    target_rgb[70:190, 90:250] = [255, 0, 0]  # Shifted red rectangle
    target_rgb[110:150, 130:210] = [0, 255, 0]  # Shifted green rectangle

    # Create corresponding depth images
    source_depth = np.full((height, width), 800, dtype=np.uint16)  # 800mm base depth
    source_depth[60:180, 80:240] = 700  # Closer rectangle

    target_depth = np.full(
        (height, width), 850, dtype=np.uint16
    )  # Slightly different base
    target_depth[70:190, 90:250] = 750  # Shifted closer rectangle

    # Save synthetic images
    from PIL import Image

    Image.fromarray(source_rgb).save("synthetic_source_safe.png")
    Image.fromarray(target_rgb).save("synthetic_target_safe.png")
    np.save("synthetic_source_depth_safe.npy", source_depth)
    np.save("synthetic_target_depth_safe.npy", target_depth)

    # Define 3D keypoints in the red rectangle area
    intrinsics = np.array(
        [
            [200.0, 0.0, 160.0],  # Adjusted for smaller image
            [0.0, 200.0, 120.0],
            [0.0, 0.0, 1.0],
        ]
    )

    # Define keypoints at known locations
    source_keypoints_3d = [
        np.array([-0.1, -0.05, 0.7]),  # Top-left of rectangle
        np.array([0.1, -0.05, 0.7]),  # Top-right of rectangle
        np.array([0.0, 0.05, 0.7]),  # Bottom-center of rectangle
    ]

    try:
        results = rgbd_keypoint_correspondence_pipeline_memory_safe(
            source_rgb_path="synthetic_source_safe.png",
            source_depth_path="synthetic_source_depth_safe.npy",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="synthetic_target_safe.png",
            target_depth_path="synthetic_target_depth_safe.npy",
            intrinsics=intrinsics,
            depth_scale=1000.0,
            similarity_threshold=0.3,  # Lower threshold for synthetic data
            visualize=True,
            save_visualization="synthetic_safe_correspondences.png",
            enable_memory_management=True,
        )

        print("Synthetic example completed!")
        print("Correspondences found:")
        for i, (src, tgt, sim) in enumerate(
            zip(
                results["source_keypoints_3d"],
                results["target_keypoints_3d"],
                results["similarities"],
            )
        ):
            print(f"  Point {i}: {src} -> {tgt} (sim: {sim:.3f})")

        print_gpu_memory_usage("Synthetic end: ")

    except Exception as e:
        print(f"Synthetic example error: {e}")
        import traceback

        traceback.print_exc()

    finally:
        # Cleanup
        for f in [
            "synthetic_source_safe.png",
            "synthetic_target_safe.png",
            "synthetic_source_depth_safe.npy",
            "synthetic_target_depth_safe.npy",
        ]:
            try:
                os.remove(f)
            except:
                pass


def test_multiple_runs():
    """
    Test running the pipeline multiple times to verify memory doesn't accumulate.
    """
    print("\n=== Testing Multiple Runs (Memory Accumulation Test) ===")

    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    source_keypoints_3d = [np.array([0.1, 0.2, 0.8]), np.array([-0.1, 0.1, 0.9])]

    # Create dummy data once
    dummy_source_depth = np.random.randint(
        500, 1500, size=(240, 320)
    )  # Smaller for faster processing
    dummy_target_depth = np.random.randint(500, 1500, size=(240, 320))
    np.save("test_source_depth.npy", dummy_source_depth)
    np.save("test_target_depth.npy", dummy_target_depth)

    try:
        for run in range(3):
            print(f"\n--- Run {run + 1} ---")
            print_gpu_memory_usage(f"Before run {run + 1}: ")

            try:
                results = rgbd_keypoint_correspondence_pipeline_memory_safe(
                    source_rgb_path="images/bear1.jpeg",
                    source_depth_path="test_source_depth.npy",
                    source_keypoints_3d=source_keypoints_3d,
                    target_rgb_path="images/bear2.jpeg",
                    target_depth_path="test_target_depth.npy",
                    intrinsics=intrinsics,
                    depth_scale=1000.0,
                    similarity_threshold=0.5,
                    visualize=False,  # Skip visualization for speed
                    enable_memory_management=True,
                )

                print(f"Run {run + 1} completed successfully")
                print_gpu_memory_usage(f"After run {run + 1}: ")

                # Force cleanup between runs
                del results
                clear_gpu_memory()

            except Exception as e:
                print(f"Error in run {run + 1}: {e}")

    finally:
        # Cleanup
        for f in ["test_source_depth.npy", "test_target_depth.npy"]:
            try:
                os.remove(f)
            except:
                pass


if __name__ == "__main__":
    print("RGBD Keypoint Correspondence Examples - Memory Safe Version")
    print("=" * 65)

    # Clear any existing GPU memory
    clear_gpu_memory()

    # # Run examples
    # example_manual_usage_memory_safe()

    # import pdb; pdb.set_trace()

    example_pipeline_usage_memory_safe()
    import pdb; pdb.set_trace()
    
    # create_synthetic_rgbd_example_memory_safe()
    # import pdb; pdb.set_trace()

    # # Test multiple runs to verify no memory accumulation
    # test_multiple_runs()

    # print("\n=== Final Summary ===")
    # print("This memory-safe version prevents GPU memory accumulation by:")
    # print("1. Using torch.no_grad() during inference")
    # print("2. Explicitly deleting intermediate tensors")
    # print("3. Clearing GPU cache after operations")
    # print("4. Moving results back to CPU when possible")
    # print("5. Proper cleanup in finally blocks")
    # print("6. Lazy initialization and cleanup of extractors")

    # print("\nKey improvements over the original:")
    # print("- Can run multiple times without memory issues")
    # print("- Monitors GPU memory usage")
    # print("- Automatic cleanup and garbage collection")
    # print("- Better error handling with proper resource cleanup")

    # print_gpu_memory_usage("Final state: ")

    # print("\nTo use with your own data:")
    # print("- Replace image paths with your RGBD image files")
    # print("- Update camera intrinsics with your camera parameters")
    # print("- Adjust depth_scale based on your depth units")
    # print("- Tune similarity_threshold based on your matching requirements")
    # print("- Use enable_memory_management=True to prevent memory issues")
