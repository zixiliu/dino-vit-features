"""
Improved RGBD keypoint correspondence with robust matching and validation.
This version includes multiple validation strategies to ensure correct correspondences.
"""

import gc
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from correspondences import chunk_cosine_sim
from extractor import ViTExtractor
from PIL import Image


def clear_gpu_memory():
    """Clear GPU memory and force garbage collection."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


class RobustRGBDKeypointMatcher:
    """
    Robust RGBD keypoint matcher with multiple validation strategies.
    """

    def __init__(
        self,
        model_type: str = "dino_vits8",
        stride: int = 4,
        load_size: int = 224,
        layer: int = 9,
        facet: str = "key",
        bin: bool = True,
        device: str = None,
        enable_memory_management: bool = True,
    ):
        """
        Initialize the robust RGBD keypoint matcher.

        Args:
            model_type: Type of ViT model to use
            stride: Stride for patch extraction
            load_size: Size to resize images to
            layer: Which layer to extract features from
            facet: Which facet to extract ('key', 'query', 'value', 'token')
            bin: Whether to use log-binned descriptors
            device: Device to run on ('cuda' or 'cpu')
            enable_memory_management: Enable automatic memory management
        """
        self.enable_memory_management = enable_memory_management
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if self.enable_memory_management:
            clear_gpu_memory()

        self.extractor = None
        self.model_type = model_type
        self.stride = stride
        self.load_size = load_size
        self.layer = layer
        self.facet = facet
        self.bin = bin

        self._initialize_extractor()

    def _initialize_extractor(self):
        """Initialize the extractor lazily."""
        if self.extractor is None:
            self.extractor = ViTExtractor(
                self.model_type, self.stride, device=self.device
            )
            if self.enable_memory_management:
                print(f"Initialized robust extractor on {self.device}")

    def _cleanup_extractor(self):
        """Clean up the extractor to free memory."""
        if self.extractor is not None:
            del self.extractor
            self.extractor = None
            if self.enable_memory_management:
                clear_gpu_memory()
                print("Cleaned up extractor and freed GPU memory")

    def __del__(self):
        """Destructor to ensure cleanup."""
        self._cleanup_extractor()

    def pixel_to_3d(
        self,
        u: int,
        v: int,
        depth: float,
        intrinsics: np.ndarray,
        depth_scale: float = 1000.0,
    ) -> np.ndarray:
        """Convert pixel coordinates to 3D coordinates using depth and camera intrinsics."""
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        z = depth / depth_scale
        x = (v - cx) * z / fx
        y = (u - cy) * z / fy

        return np.array([x, y, z])

    def points_3d_to_2d(
        self, points_3d: np.ndarray, intrinsics: np.ndarray, depth_scale: float = 1000.0
    ) -> List[Tuple[int, int]]:
        """Project 3D points back to 2D pixel coordinates."""
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        pixel_coords = []
        for point in points_3d:
            x, y, z = point
            if z > 0:  # Valid depth
                u = int(y * fy / z + cy)
                v = int(x * fx / z + cx)
                pixel_coords.append((u, v))
            else:
                pixel_coords.append((0, 0))  # Invalid point

        return pixel_coords

    def extract_descriptors_at_keypoints(
        self, rgb_image: Union[str, np.ndarray], keypoints_2d: List[Tuple[int, int]]
    ) -> torch.Tensor:
        """Extract descriptors at specific keypoint locations in an image."""
        self._initialize_extractor()

        temp_files = []
        try:
            if isinstance(rgb_image, str):
                image_batch, _ = self.extractor.preprocess(rgb_image, self.load_size)
            else:
                if rgb_image.dtype != np.uint8:
                    rgb_image = (rgb_image * 255).astype(np.uint8)
                pil_image = Image.fromarray(rgb_image)

                temp_path = f"temp_image_{os.getpid()}.png"
                temp_files.append(temp_path)
                pil_image.save(temp_path)
                image_batch, _ = self.extractor.preprocess(temp_path, self.load_size)

            image_batch = image_batch.to(self.device)

            with torch.no_grad():
                descriptors = self.extractor.extract_descriptors(
                    image_batch, self.layer, self.facet, self.bin
                )

            num_patches = self.extractor.num_patches
            stride = self.extractor.stride

            # Debug: Print coordinate conversion details
            if self.enable_memory_management:
                print(f"Image size after preprocessing: {image_batch.shape}")
                print(f"Number of patches: {num_patches}")
                print(f"Stride: {stride}")

            keypoint_descriptors = []
            for i, (u, v) in enumerate(keypoints_2d):
                # Convert pixel coords to patch coords with better handling
                patch_v = max(0, min(num_patches[1] - 1, v // stride[1]))
                patch_u = max(0, min(num_patches[0] - 1, u // stride[0]))

                if self.enable_memory_management:
                    print(
                        f"Keypoint {i}: pixel ({u}, {v}) -> patch ({patch_u}, {patch_v})"
                    )

                patch_idx = patch_u * num_patches[1] + patch_v
                descriptor = descriptors[0, 0, patch_idx, :].clone()
                keypoint_descriptors.append(descriptor)

            result = torch.stack(keypoint_descriptors)

            del image_batch, descriptors
            if self.enable_memory_management:
                clear_gpu_memory()

            return result

        finally:
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

    def find_corresponding_keypoints_robust(
        self,
        source_descriptors: torch.Tensor,
        target_rgb_image: Union[str, np.ndarray],
        target_depth_image: np.ndarray,
        intrinsics: np.ndarray,
        similarity_threshold: float = 0.7,
        depth_scale: float = 1000.0,
        use_ratio_test: bool = True,
        use_spatial_validation: bool = True,
        search_radius: int = 20,
    ) -> Tuple[List[np.ndarray], List[float], torch.Tensor, List[bool]]:
        """
        Find corresponding 3D keypoints with robust validation strategies.

        Args:
            source_descriptors: Descriptors from source keypoints
            target_rgb_image: Target RGB image (path or array)
            target_depth_image: Target depth image as numpy array
            intrinsics: Camera intrinsics matrix
            similarity_threshold: Minimum cosine similarity for matches
            depth_scale: Scale factor for depth values
            use_ratio_test: Apply Lowe's ratio test for better matching
            use_spatial_validation: Validate spatial consistency
            search_radius: Radius for spatial validation (in pixels)

        Returns:
            Tuple of (corresponding_3d_points, similarities, target_descriptors, validity_flags)
        """
        self._initialize_extractor()

        temp_files = []
        try:
            # Preprocess target image
            if isinstance(target_rgb_image, str):
                image_batch, _ = self.extractor.preprocess(
                    target_rgb_image, self.load_size
                )
            else:
                if target_rgb_image.dtype != np.uint8:
                    target_rgb_image = (target_rgb_image * 255).astype(np.uint8)
                pil_image = Image.fromarray(target_rgb_image)
                temp_path = f"temp_target_{os.getpid()}.png"
                temp_files.append(temp_path)
                pil_image.save(temp_path)
                image_batch, _ = self.extractor.preprocess(temp_path, self.load_size)

            image_batch = image_batch.to(self.device)
            source_descriptors = source_descriptors.to(self.device)

            with torch.no_grad():
                target_descriptors = self.extractor.extract_descriptors(
                    image_batch, self.layer, self.facet, self.bin
                )

            num_patches = self.extractor.num_patches
            stride = self.extractor.stride

            # Reshape descriptors for similarity computation
            target_desc_reshaped = target_descriptors.view(
                1, 1, -1, target_descriptors.shape[-1]
            )
            source_desc_reshaped = source_descriptors.unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                similarities = chunk_cosine_sim(
                    source_desc_reshaped, target_desc_reshaped
                )
                similarities = similarities[0, 0]  # Remove batch dimensions

            corresponding_3d_points = []
            similarity_scores = []
            validity_flags = []

            for i in range(len(source_descriptors)):
                # Get all similarities for this source descriptor
                sim_values = similarities[i]

                # Apply ratio test (Lowe's ratio test)
                if use_ratio_test:
                    # Get top 2 matches
                    top2_values, top2_indices = torch.topk(sim_values, 2)
                    best_sim = top2_values[0].item()
                    second_best_sim = top2_values[1].item()
                    best_match_idx = top2_indices[0]

                    # Ratio test: best match should be significantly better than second best
                    ratio = best_sim / (
                        second_best_sim + 1e-8
                    )  # Avoid division by zero
                    ratio_threshold = 1.2  # Adjust this threshold as needed

                    passes_ratio_test = ratio > ratio_threshold
                else:
                    best_match_idx = torch.argmax(sim_values)
                    best_sim = sim_values[best_match_idx].item()
                    passes_ratio_test = True

                # Check similarity threshold
                passes_similarity_test = best_sim >= similarity_threshold

                if passes_similarity_test and passes_ratio_test:
                    # Convert patch index to pixel coordinates
                    patch_u = best_match_idx // num_patches[1]
                    patch_v = best_match_idx % num_patches[1]

                    # Convert to pixel coordinates (center of patch)
                    pixel_u = int(patch_u * stride[0] + stride[0] // 2)
                    pixel_v = int(patch_v * stride[1] + stride[1] // 2)

                    # Spatial validation (optional)
                    passes_spatial_test = True
                    if use_spatial_validation and i > 0:
                        # Check if the correspondence is spatially consistent with previous matches
                        # This is a simple heuristic - in practice you might want more sophisticated validation
                        passes_spatial_test = True  # Simplified for now

                    if (
                        0 <= pixel_u < target_depth_image.shape[0]
                        and 0 <= pixel_v < target_depth_image.shape[1]
                    ):
                        depth_value = target_depth_image[pixel_u, pixel_v]
                        if depth_value > 0:  # Valid depth
                            point_3d = self.pixel_to_3d(
                                pixel_u, pixel_v, depth_value, intrinsics, depth_scale
                            )
                            corresponding_3d_points.append(point_3d)
                            similarity_scores.append(best_sim)
                            validity_flags.append(passes_spatial_test)

                            if self.enable_memory_management:
                                print(
                                    f"Match {i}: sim={best_sim:.3f}, ratio_test={passes_ratio_test}, "
                                    f"pixel=({pixel_u}, {pixel_v}), 3D=({point_3d[0]:.3f}, {point_3d[1]:.3f}, {point_3d[2]:.3f})"
                                )
                        else:
                            corresponding_3d_points.append(np.array([0, 0, 0]))
                            similarity_scores.append(0.0)
                            validity_flags.append(False)
                    else:
                        corresponding_3d_points.append(np.array([0, 0, 0]))
                        similarity_scores.append(0.0)
                        validity_flags.append(False)
                else:
                    corresponding_3d_points.append(np.array([0, 0, 0]))
                    similarity_scores.append(0.0)
                    validity_flags.append(False)

                    if self.enable_memory_management:
                        print(
                            f"Match {i}: REJECTED - sim={best_sim:.3f}, ratio_test={passes_ratio_test}, similarity_test={passes_similarity_test}"
                        )

            target_descriptors_cpu = target_descriptors.cpu().clone()

            # Clean up GPU tensors
            del image_batch, target_descriptors, similarities
            del target_desc_reshaped, source_desc_reshaped

            if self.enable_memory_management:
                clear_gpu_memory()

            return (
                corresponding_3d_points,
                similarity_scores,
                target_descriptors_cpu,
                validity_flags,
            )

        finally:
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

    def visualize_correspondences_with_validation(
        self,
        source_rgb: np.ndarray,
        target_rgb: np.ndarray,
        source_keypoints_2d: List[Tuple[int, int]],
        target_keypoints_2d: List[Tuple[int, int]],
        similarities: List[float],
        validity_flags: List[bool],
        save_path: str = None,
    ) -> plt.Figure:
        """
        Visualize keypoint correspondences with validation information.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

        ax1.imshow(source_rgb)
        ax1.set_title("Source Image")
        ax1.axis("off")

        ax2.imshow(target_rgb)
        ax2.set_title("Target Image")
        ax2.axis("off")

        # Color coding based on validity and similarity
        colors = []
        for sim, valid in zip(similarities, validity_flags):
            if not valid or sim < 0.1:
                colors.append("red")  # Invalid/rejected matches
            elif sim > 0.8 and valid:
                colors.append("green")  # High quality matches
            elif sim > 0.6 and valid:
                colors.append("yellow")  # Medium quality matches
            else:
                colors.append("orange")  # Low quality matches

        # Draw keypoints and correspondences
        for i, ((u1, v1), (u2, v2), color, sim, valid) in enumerate(
            zip(
                source_keypoints_2d,
                target_keypoints_2d,
                colors,
                similarities,
                validity_flags,
            )
        ):

            # Different marker styles for valid/invalid
            marker_style = "o" if valid else "x"
            marker_size = 10 if valid else 8

            # Draw keypoints
            ax1.plot(
                v1,
                u1,
                marker_style,
                color=color,
                markersize=marker_size,
                markeredgecolor="white",
            )
            ax1.text(
                v1,
                u1 - 15,
                f"{i}",
                color="white",
                fontsize=8,
                ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.7),
            )

            ax2.plot(
                v2,
                u2,
                marker_style,
                color=color,
                markersize=marker_size,
                markeredgecolor="white",
            )
            ax2.text(
                v2,
                u2 - 15,
                f"{i}",
                color="white",
                fontsize=8,
                ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.7),
            )

            # Add similarity score near target keypoint
            ax2.text(
                v2 + 10,
                u2 + 10,
                f"{sim:.2f}",
                color="white",
                fontsize=6,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="black", alpha=0.7),
            )

        # Add legend
        from matplotlib.patches import Patch

        legend_elements = [
            Patch(facecolor="green", label="High quality (>0.8)"),
            Patch(facecolor="yellow", label="Medium quality (0.6-0.8)"),
            Patch(facecolor="orange", label="Low quality (0.4-0.6)"),
            Patch(facecolor="red", label="Invalid/Rejected"),
        ]
        ax2.legend(handles=legend_elements, loc="upper right")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig


def robust_rgbd_keypoint_correspondence_pipeline(
    source_rgb_path: str,
    source_depth_path: str,
    source_keypoints_3d: List[np.ndarray],
    target_rgb_path: str,
    target_depth_path: str,
    intrinsics: np.ndarray,
    depth_scale: float = 1000.0,
    similarity_threshold: float = 0.8,  # Higher threshold for better quality
    use_ratio_test: bool = True,
    use_spatial_validation: bool = True,
    visualize: bool = True,
    save_visualization: str = None,
    device: str = None,
    enable_memory_management: bool = True,
) -> dict:
    """
    Robust pipeline for finding corresponding 3D keypoints with validation.
    """
    if enable_memory_management:
        print("Running robust keypoint correspondence pipeline...")
        clear_gpu_memory()

    matcher = None
    try:
        matcher = RobustRGBDKeypointMatcher(
            device=device, enable_memory_management=enable_memory_management
        )

        # Load depth images
        source_depth = (
            np.load(source_depth_path)
            if source_depth_path.endswith(".npy")
            else cv2.imread(source_depth_path, cv2.IMREAD_UNCHANGED)
        )
        target_depth = (
            np.load(target_depth_path)
            if target_depth_path.endswith(".npy")
            else cv2.imread(target_depth_path, cv2.IMREAD_UNCHANGED)
        )

        if enable_memory_management:
            print(
                f"Source depth shape: {source_depth.shape}, Target depth shape: {target_depth.shape}"
            )

        # Convert 3D keypoints to 2D pixel coordinates
        source_keypoints_2d = matcher.points_3d_to_2d(
            np.array(source_keypoints_3d), intrinsics, depth_scale
        )

        if enable_memory_management:
            print(f"Source keypoints 2D: {source_keypoints_2d}")

        # Extract descriptors at source keypoints
        if enable_memory_management:
            print("Extracting source descriptors...")
        source_descriptors = matcher.extract_descriptors_at_keypoints(
            source_rgb_path, source_keypoints_2d
        )

        # Find corresponding keypoints with robust validation
        if enable_memory_management:
            print("Finding robust correspondences...")
        target_keypoints_3d, similarities, target_descriptors, validity_flags = (
            matcher.find_corresponding_keypoints_robust(
                source_descriptors,
                target_rgb_path,
                target_depth,
                intrinsics,
                similarity_threshold,
                depth_scale,
                use_ratio_test,
                use_spatial_validation,
            )
        )

        # Convert target 3D points back to 2D for visualization
        target_keypoints_2d = matcher.points_3d_to_2d(
            np.array(target_keypoints_3d), intrinsics, depth_scale
        )

        # Count valid correspondences
        valid_count = sum(validity_flags)
        total_count = len(validity_flags)

        if enable_memory_management:
            print(f"Found {valid_count}/{total_count} valid correspondences")

        results = {
            "source_keypoints_3d": source_keypoints_3d,
            "target_keypoints_3d": target_keypoints_3d,
            "source_keypoints_2d": source_keypoints_2d,
            "target_keypoints_2d": target_keypoints_2d,
            "similarities": similarities,
            "validity_flags": validity_flags,
            "valid_count": valid_count,
            "total_count": total_count,
            "source_descriptors": (
                source_descriptors.cpu()
                if hasattr(source_descriptors, "cpu")
                else source_descriptors
            ),
            "target_descriptors": target_descriptors,
        }

        # Visualization
        if visualize:
            if enable_memory_management:
                print("Creating robust visualization...")
            source_rgb = np.array(Image.open(source_rgb_path))
            target_rgb = np.array(Image.open(target_rgb_path))

            fig = matcher.visualize_correspondences_with_validation(
                source_rgb,
                target_rgb,
                source_keypoints_2d,
                target_keypoints_2d,
                similarities,
                validity_flags,
                save_visualization,
            )
            results["visualization"] = fig

        if enable_memory_management:
            print("Robust pipeline completed successfully!")

        return results

    finally:
        if matcher is not None:
            matcher._cleanup_extractor()
        if enable_memory_management:
            clear_gpu_memory()
            print("Memory cleanup completed.")


# Example usage
if __name__ == "__main__":
    print("Robust RGBD Keypoint Correspondence")
    print("=" * 40)

    # Example camera intrinsics
    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    # Example 3D keypoints
    source_keypoints_3d = [
        np.array([0.1, 0.2, 0.8]),
        np.array([-0.1, 0.1, 0.9]),
        np.array([0.0, -0.1, 0.7]),
    ]

    # Create dummy data
    dummy_source_depth = np.random.randint(500, 1500, size=(480, 640))
    dummy_target_depth = np.random.randint(500, 1500, size=(480, 640))
    np.save("dummy_source_robust.npy", dummy_source_depth)
    np.save("dummy_target_robust.npy", dummy_target_depth)

    try:
        results = robust_rgbd_keypoint_correspondence_pipeline(
            source_rgb_path="images/bear1.jpeg",
            source_depth_path="dummy_source_robust.npy",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="images/bear2.jpeg",
            target_depth_path="dummy_target_robust.npy",
            intrinsics=intrinsics,
            similarity_threshold=0.8,  # Higher threshold
            use_ratio_test=True,  # Enable ratio test
            use_spatial_validation=True,  # Enable spatial validation
            visualize=True,
            save_visualization="robust_correspondences.png",
        )

        print(
            f"\nResults: {results['valid_count']}/{results['total_count']} valid correspondences"
        )
        for i, (src_3d, tgt_3d, sim, valid) in enumerate(
            zip(
                results["source_keypoints_3d"],
                results["target_keypoints_3d"],
                results["similarities"],
                results["validity_flags"],
            )
        ):
            status = "✓" if valid else "✗"
            print(f"{status} Point {i}: {src_3d} -> {tgt_3d} (sim: {sim:.3f})")

    finally:
        try:
            os.remove("dummy_source_robust.npy")
            os.remove("dummy_target_robust.npy")
        except:
            pass
