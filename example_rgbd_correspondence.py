#!/usr/bin/env python3
"""
Example script demonstrating how to use the RGBD keypoint correspondence functionality.

This script shows how to:
1. Input 3D keypoints from an RGBD image
2. Extract descriptors for those keypoints
3. Find corresponding descriptors in a new RGBD image
4. Get the corresponding 3D keypoints
"""

import matplotlib.pyplot as plt
import numpy as np
from rgbd_keypoint_correspondence import (
    rgbd_keypoint_correspondence_pipeline,
    RGBDKeypointMatcher,
)


def example_manual_usage():
    """
    Example showing manual step-by-step usage of the RGBDKeypointMatcher class.
    """
    print("=== Manual Usage Example ===")

    # Initialize the matcher
    matcher = RGBDKeypointMatcher(
        model_type="dino_vits8", stride=4, load_size=224, layer=9, facet="key", bin=True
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
    # Note: Replace with your actual image paths
    source_rgb_path = "images/handsoap1.png"  # Use existing example image

    try:
        source_descriptors = matcher.extract_descriptors_at_keypoints(
            source_rgb_path, source_keypoints_2d
        )
        print(f"\nExtracted descriptors shape: {source_descriptors.shape}")
        print(f"Descriptor dimension: {source_descriptors.shape[1]}")

    except Exception as e:
        print(f"Error extracting descriptors: {e}")
        print("Make sure your image paths are correct!")
        return

    # Step 4: Find correspondences in target image
    target_rgb_path = "images/handsoap2.png"  # Use existing example image

    # Create dummy depth image for demonstration
    dummy_depth = np.random.randint(500, 1500, size=(480, 640))  # Random depth in mm

    try:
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

        print(f"\nFound {len(target_keypoints_3d)} corresponding points:")
        for i, (tgt_3d, sim) in enumerate(zip(target_keypoints_3d, similarities)):
            print(
                f"  Point {i}: [{tgt_3d[0]:.3f}, {tgt_3d[1]:.3f}, {tgt_3d[2]:.3f}] (sim: {sim:.3f})"
            )

    except Exception as e:
        print(f"Error finding correspondences: {e}")


def example_pipeline_usage():
    """
    Example showing usage of the complete pipeline function.
    """
    print("\n=== Pipeline Usage Example ===")

    # Camera intrinsics
    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    # Source 3D keypoints
    source_keypoints_3d = [
        np.array([0.1, 0.2, 0.8]),
        np.array([-0.1, 0.1, 0.9]),
        np.array([0.0, -0.1, 0.7]),
    ]

    # Create dummy depth files for demonstration
    dummy_source_depth = np.random.randint(500, 1500, size=(480, 640))
    dummy_target_depth = np.random.randint(500, 1500, size=(480, 640))

    np.save("dummy_source_depth.npy", dummy_source_depth)
    np.save("dummy_target_depth.npy", dummy_target_depth)

    try:
        # Run the complete pipeline
        results = rgbd_keypoint_correspondence_pipeline(
            source_rgb_path="images/handsoap1.png",
            source_depth_path="dummy_source_depth.npy",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="images/handsoap2.png",
            target_depth_path="dummy_target_depth.npy",
            intrinsics=intrinsics,
            depth_scale=1000.0,
            similarity_threshold=0.5,
            visualize=True,
            save_visualization="rgbd_correspondences_demo.png",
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

    except Exception as e:
        print(f"Pipeline error: {e}")

    # Cleanup
    import os

    try:
        os.remove("dummy_source_depth.npy")
        os.remove("dummy_target_depth.npy")
    except:
        pass


def create_synthetic_rgbd_example():
    """
    Create a synthetic example with generated RGBD data for testing.
    """
    print("\n=== Synthetic RGBD Example ===")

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

    Image.fromarray(source_rgb).save("synthetic_source.png")
    Image.fromarray(target_rgb).save("synthetic_target.png")
    np.save("synthetic_source_depth.npy", source_depth)
    np.save("synthetic_target_depth.npy", target_depth)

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
        results = rgbd_keypoint_correspondence_pipeline(
            source_rgb_path="synthetic_source.png",
            source_depth_path="synthetic_source_depth.npy",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="synthetic_target.png",
            target_depth_path="synthetic_target_depth.npy",
            intrinsics=intrinsics,
            depth_scale=1000.0,
            similarity_threshold=0.3,  # Lower threshold for synthetic data
            visualize=True,
            save_visualization="synthetic_correspondences.png",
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

    except Exception as e:
        print(f"Synthetic example error: {e}")

    # Cleanup
    import os

    for f in [
        "synthetic_source.png",
        "synthetic_target.png",
        "synthetic_source_depth.npy",
        "synthetic_target_depth.npy",
    ]:
        try:
            os.remove(f)
        except:
            pass


if __name__ == "__main__":
    print("RGBD Keypoint Correspondence Examples")
    print("=====================================")

    # import torch
    # import os
    # torch.cuda.set_device(0)
    # torch.cuda.empty_cache()
    
    # print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    # print("Current device:", torch.cuda.current_device())
    # print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    # Run examples
    example_manual_usage()
    example_pipeline_usage()
    create_synthetic_rgbd_example()

    print("\n=== Summary ===")
    print("This demonstrates the complete workflow for RGBD keypoint correspondence:")
    print("1. Start with 3D keypoints from your first RGBD image")
    print("2. Extract DINO ViT descriptors at those keypoint locations")
    print("3. Find matching descriptors in a second RGBD image")
    print("4. Convert the matches back to 3D coordinates using depth")
    print("5. Visualize the correspondences")

    print("\nTo use with your own data:")
    print("- Replace image paths with your RGBD image files")
    print("- Update camera intrinsics with your camera parameters")
    print("- Adjust depth_scale based on your depth units")
    print("- Tune similarity_threshold based on your matching requirements")
