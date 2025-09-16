"""
Memory-safe version of RGBD keypoint correspondence with proper GPU memory management.
This version includes proper cleanup and memory management to prevent GPU memory accumulation.
"""

import gc
import os
from pathlib import Path
from typing import List, Tuple, Union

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


class RGBDKeypointMatcherMemorySafe:
    """
    Memory-safe version of RGBDKeypointMatcher with proper GPU memory management.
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
        Initialize the RGBD keypoint matcher with memory management.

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

        # Clear memory before initializing
        if self.enable_memory_management:
            clear_gpu_memory()

        self.extractor = None
        self.model_type = model_type
        self.stride = stride
        self.load_size = load_size
        self.layer = layer
        self.facet = facet
        self.bin = bin

        # Initialize extractor lazily to save memory
        self._initialize_extractor()

    def _initialize_extractor(self):
        """Initialize the extractor lazily."""
        if self.extractor is None:
            self.extractor = ViTExtractor(
                self.model_type, self.stride, device=self.device
            )
            if self.enable_memory_management:
                print(f"Initialized extractor on {self.device}")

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
        """
        Convert pixel coordinates to 3D coordinates using depth and camera intrinsics.

        Args:
            u, v: Pixel coordinates (row, col)
            depth: Depth value at that pixel
            intrinsics: 3x3 camera intrinsics matrix
            depth_scale: Scale factor for depth (e.g., 1000 for mm to m)

        Returns:
            3D point as [x, y, z]
        """
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        z = depth / depth_scale
        x = (v - cx) * z / fx
        y = (u - cy) * z / fy

        return np.array([x, y, z])

    def points_3d_to_2d(
        self, points_3d: np.ndarray, intrinsics: np.ndarray, depth_scale: float = 1000.0
    ) -> List[Tuple[int, int]]:
        """
        Project 3D points back to 2D pixel coordinates.

        Args:
            points_3d: Array of 3D points, shape (N, 3)
            intrinsics: 3x3 camera intrinsics matrix
            depth_scale: Scale factor for depth

        Returns:
            List of (u, v) pixel coordinates
        """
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
        """
        Extract descriptors at specific keypoint locations in an image.

        Args:
            rgb_image: Path to RGB image or numpy array
            keypoints_2d: List of (u, v) pixel coordinates

        Returns:
            Descriptors tensor of shape (num_keypoints, descriptor_dim)
        """
        self._initialize_extractor()

        # Preprocess image
        temp_files = []
        try:
            if isinstance(rgb_image, str):
                image_batch, _ = self.extractor.preprocess(rgb_image, self.load_size)
            else:
                # Convert numpy array to PIL Image
                if rgb_image.dtype != np.uint8:
                    rgb_image = (rgb_image * 255).astype(np.uint8)
                pil_image = Image.fromarray(rgb_image)

                # Save temporarily and preprocess
                temp_path = f"temp_image_{os.getpid()}.png"
                temp_files.append(temp_path)
                pil_image.save(temp_path)
                image_batch, _ = self.extractor.preprocess(temp_path, self.load_size)

            # Move to device and extract descriptors
            image_batch = image_batch.to(self.device)

            with torch.no_grad():  # Save memory during inference
                descriptors = self.extractor.extract_descriptors(
                    image_batch, self.layer, self.facet, self.bin
                )

            # Get patch dimensions
            num_patches = self.extractor.num_patches
            stride = self.extractor.stride

            # Convert pixel coordinates to patch coordinates
            keypoint_descriptors = []
            for u, v in keypoints_2d:
                # Convert pixel coords to patch coords
                patch_v = max(0, min(num_patches[1] - 1, v // stride[1]))
                patch_u = max(0, min(num_patches[0] - 1, u // stride[0]))

                # Get descriptor at this patch location
                patch_idx = patch_u * num_patches[1] + patch_v
                descriptor = descriptors[
                    0, 0, patch_idx, :
                ].clone()  # Clone to avoid memory leaks
                keypoint_descriptors.append(descriptor)

            result = torch.stack(keypoint_descriptors)

            # Clean up intermediate tensors
            del image_batch, descriptors
            if self.enable_memory_management:
                clear_gpu_memory()

            return result

        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

    def find_corresponding_keypoints(
        self,
        source_descriptors: torch.Tensor,
        target_rgb_image: Union[str, np.ndarray],
        target_depth_image: np.ndarray,
        intrinsics: np.ndarray,
        similarity_threshold: float = 0.7,
        depth_scale: float = 1000.0,
    ) -> Tuple[List[np.ndarray], List[float], torch.Tensor]:
        """
        Find corresponding 3D keypoints in a target RGBD image.

        Args:
            source_descriptors: Descriptors from source keypoints
            target_rgb_image: Target RGB image (path or array)
            target_depth_image: Target depth image as numpy array
            intrinsics: Camera intrinsics matrix
            similarity_threshold: Minimum cosine similarity for matches
            depth_scale: Scale factor for depth values

        Returns:
            Tuple of (corresponding_3d_points, similarities, target_descriptors)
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

            # Move to device
            image_batch = image_batch.to(self.device)
            source_descriptors = source_descriptors.to(self.device)

            # Extract all descriptors from target image
            with torch.no_grad():  # Save memory during inference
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

            # Compute similarities in chunks to save memory
            with torch.no_grad():
                similarities = chunk_cosine_sim(
                    source_desc_reshaped, target_desc_reshaped
                )
                similarities = similarities[0, 0]  # Remove batch dimensions

            corresponding_3d_points = []
            similarity_scores = []

            # Process each source descriptor
            for i in range(len(source_descriptors)):
                # Find best match for this source descriptor
                best_match_idx = torch.argmax(similarities[i])
                best_similarity = similarities[i, best_match_idx].item()

                if best_similarity >= similarity_threshold:
                    # Convert patch index to pixel coordinates
                    patch_u = best_match_idx // num_patches[1]
                    patch_v = best_match_idx % num_patches[1]

                    # Convert to pixel coordinates (center of patch)
                    pixel_u = int(patch_u * stride[0] + stride[0] // 2)
                    pixel_v = int(patch_v * stride[1] + stride[1] // 2)

                    # Get depth value and convert to 3D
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
                            similarity_scores.append(best_similarity)
                        else:
                            corresponding_3d_points.append(np.array([0, 0, 0]))
                            similarity_scores.append(0.0)
                    else:
                        corresponding_3d_points.append(np.array([0, 0, 0]))
                        similarity_scores.append(0.0)
                else:
                    corresponding_3d_points.append(np.array([0, 0, 0]))
                    similarity_scores.append(0.0)

            # Move result back to CPU to save GPU memory
            target_descriptors_cpu = target_descriptors.cpu().clone()

            # Clean up GPU tensors
            del image_batch, target_descriptors, similarities
            del target_desc_reshaped, source_desc_reshaped

            if self.enable_memory_management:
                clear_gpu_memory()

            return corresponding_3d_points, similarity_scores, target_descriptors_cpu

        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

    def visualize_correspondences(
        self,
        source_rgb: np.ndarray,
        target_rgb: np.ndarray,
        source_keypoints_2d: List[Tuple[int, int]],
        target_keypoints_2d: List[Tuple[int, int]],
        similarities: List[float],
        save_path: str = None,
    ) -> plt.Figure:
        """
        Visualize keypoint correspondences between two images.

        Args:
            source_rgb: Source RGB image
            target_rgb: Target RGB image
            source_keypoints_2d: Source keypoints in 2D
            target_keypoints_2d: Target keypoints in 2D
            similarities: Similarity scores for each correspondence
            save_path: Optional path to save the visualization

        Returns:
            matplotlib Figure object
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

        ax1.imshow(source_rgb)
        ax1.set_title("Source Image (Memory Safe)")
        ax1.axis("off")

        ax2.imshow(target_rgb)
        ax2.set_title("Target Image (Memory Safe)")
        ax2.axis("off")

        # Colors for different similarity ranges
        colors = []
        for sim in similarities:
            if sim > 0.8:
                colors.append("green")
            elif sim > 0.6:
                colors.append("yellow")
            elif sim > 0.4:
                colors.append("orange")
            else:
                colors.append("red")

        # Draw keypoints and correspondences
        for i, ((u1, v1), (u2, v2), color, sim) in enumerate(
            zip(source_keypoints_2d, target_keypoints_2d, colors, similarities)
        ):

            # Draw keypoints
            ax1.plot(v1, u1, "o", color=color, markersize=8, markeredgecolor="white")
            ax1.text(v1, u1 - 10, f"{i}", color="white", fontsize=8, ha="center")

            ax2.plot(v2, u2, "o", color=color, markersize=8, markeredgecolor="white")
            ax2.text(v2, u2 - 10, f"{i}", color="white", fontsize=8, ha="center")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig


def rgbd_keypoint_correspondence_pipeline_memory_safe(
    source_rgb_path: str,
    source_depth_path: str,
    source_keypoints_3d: List[np.ndarray],
    target_rgb_path: str,
    target_depth_path: str,
    intrinsics: np.ndarray,
    depth_scale: float = 1000.0,
    similarity_threshold: float = 0.7,
    visualize: bool = True,
    save_visualization: str = None,
    device: str = None,
    enable_memory_management: bool = True,
) -> dict:
    """
    Memory-safe pipeline for finding corresponding 3D keypoints between two RGBD images.

    Args:
        source_rgb_path: Path to source RGB image
        source_depth_path: Path to source depth image
        source_keypoints_3d: List of 3D keypoints in source image
        target_rgb_path: Path to target RGB image
        target_depth_path: Path to target depth image
        intrinsics: Camera intrinsics matrix
        depth_scale: Scale factor for depth values
        similarity_threshold: Minimum similarity for correspondences
        visualize: Whether to create visualization
        save_visualization: Path to save visualization
        device: Device to use ('cuda', 'cpu', or None for auto)
        enable_memory_management: Enable automatic memory management

    Returns:
        Dictionary containing results
    """
    if enable_memory_management:
        print("Running memory-safe pipeline...")
        clear_gpu_memory()  # Clear memory at start

    matcher = None
    try:
        # Initialize matcher
        matcher = RGBDKeypointMatcherMemorySafe(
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

        # Convert 3D keypoints to 2D pixel coordinates
        source_keypoints_2d = matcher.points_3d_to_2d(
            np.array(source_keypoints_3d), intrinsics, depth_scale
        )

        # Extract descriptors at source keypoints
        if enable_memory_management:
            print("Extracting source descriptors...")
        source_descriptors = matcher.extract_descriptors_at_keypoints(
            source_rgb_path, source_keypoints_2d
        )

        # Find corresponding keypoints in target image
        if enable_memory_management:
            print("Finding correspondences...")
        target_keypoints_3d, similarities, target_descriptors = (
            matcher.find_corresponding_keypoints(
                source_descriptors,
                target_rgb_path,
                target_depth,
                intrinsics,
                similarity_threshold,
                depth_scale,
            )
        )

        # Convert target 3D points back to 2D for visualization
        target_keypoints_2d = matcher.points_3d_to_2d(
            np.array(target_keypoints_3d), intrinsics, depth_scale
        )

        results = {
            "source_keypoints_3d": source_keypoints_3d,
            "target_keypoints_3d": target_keypoints_3d,
            "source_keypoints_2d": source_keypoints_2d,
            "target_keypoints_2d": target_keypoints_2d,
            "similarities": similarities,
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
                print("Creating visualization...")
            source_rgb = np.array(Image.open(source_rgb_path))
            target_rgb = np.array(Image.open(target_rgb_path))

            fig = matcher.visualize_correspondences(
                source_rgb,
                target_rgb,
                source_keypoints_2d,
                target_keypoints_2d,
                similarities,
                save_visualization,
            )
            results["visualization"] = fig

        if enable_memory_management:
            print("Pipeline completed successfully!")

        return results

    finally:
        # Ensure cleanup
        if matcher is not None:
            matcher._cleanup_extractor()
        if enable_memory_management:
            clear_gpu_memory()
            print("Memory cleanup completed.")


# Memory usage monitoring utilities
def get_gpu_memory_usage():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return {
            "allocated": torch.cuda.memory_allocated() / 1024**2,
            "reserved": torch.cuda.memory_reserved() / 1024**2,
            "max_allocated": torch.cuda.max_memory_allocated() / 1024**2,
        }
    return {"allocated": 0, "reserved": 0, "max_allocated": 0}


def print_gpu_memory_usage(prefix=""):
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        usage = get_gpu_memory_usage()
        print(
            f"{prefix}GPU Memory - Allocated: {usage['allocated']:.1f}MB, "
            f"Reserved: {usage['reserved']:.1f}MB, Max: {usage['max_allocated']:.1f}MB"
        )
    else:
        print(f"{prefix}Using CPU (no GPU available)")


# Example usage
if __name__ == "__main__":
    print("RGBD Keypoint Correspondence - Memory Safe Version")
    print("=" * 55)

    # Monitor initial memory
    print_gpu_memory_usage("Initial: ")

    # Example camera intrinsics (replace with your actual values)
    intrinsics = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])

    # Example 3D keypoints (replace with your actual keypoints)
    source_keypoints_3d = [
        np.array([0.1, 0.2, 0.8]),  # Example 3D point 1
        np.array([-0.1, 0.1, 0.9]),  # Example 3D point 2
        np.array([0.0, -0.1, 0.7]),  # Example 3D point 3
    ]

    # Create dummy data for testing
    dummy_source_depth = np.random.randint(500, 1500, size=(480, 640))
    dummy_target_depth = np.random.randint(500, 1500, size=(480, 640))
    np.save("dummy_source_depth_safe.npy", dummy_source_depth)
    np.save("dummy_target_depth_safe.npy", dummy_target_depth)

    try:
        # Run the memory-safe pipeline
        results = rgbd_keypoint_correspondence_pipeline_memory_safe(
            source_rgb_path="images/bear1.jpeg",
            source_depth_path="dummy_source_depth_safe.npy",
            source_keypoints_3d=source_keypoints_3d,
            target_rgb_path="images/bear2.jpeg",
            target_depth_path="dummy_target_depth_safe.npy",
            intrinsics=intrinsics,
            visualize=True,
            save_visualization="memory_safe_correspondences.png",
            enable_memory_management=True,
        )

        print("\nFound correspondences:")
        for i, (src_3d, tgt_3d, sim) in enumerate(
            zip(
                results["source_keypoints_3d"],
                results["target_keypoints_3d"],
                results["similarities"],
            )
        ):
            print(f"Keypoint {i}: {src_3d} -> {tgt_3d} (similarity: {sim:.3f})")

        # Monitor final memory
        print_gpu_memory_usage("Final: ")

    finally:
        # Cleanup
        try:
            os.remove("dummy_source_depth_safe.npy")
            os.remove("dummy_target_depth_safe.npy")
        except:
            pass
