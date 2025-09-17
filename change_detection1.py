import numpy as np
import rasterio
from rasterio import features
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to prevent memory issues
import matplotlib.pyplot as plt
from skimage import exposure, morphology, transform
from skimage.measure import label, regionprops
import geopandas as gpd
from shapely.geometry import Polygon
import os
import warnings
import zipfile
from datetime import datetime
import glob
warnings.filterwarnings('ignore')

class ChangeDetector:
    def __init__(self, image1_path, image2_path):
        self.image1_path = image1_path
        self.image2_path = image2_path
        self.image1 = None
        self.image2 = None
        self.profile = None
        self.change_mask = None
        self.bounds = None
        self.crs = None
        
    def load_images(self):
        print("Loading images...")
        
        with rasterio.open(self.image1_path) as src:
            self.image1 = src.read()
            self.profile = src.profile
            self.bounds = src.bounds
            self.crs = src.crs
            
            if self.image1.dtype != np.float32:
                self.image1 = self.image1.astype(np.float32)
            
            # Normalize each band
            for i in range(self.image1.shape[0]):
                self.image1[i] = exposure.rescale_intensity(self.image1[i], out_range=(0, 1))
        
        with rasterio.open(self.image2_path) as src:
            self.image2 = src.read()
            
            if self.image2.dtype != np.float32:
                self.image2 = self.image2.astype(np.float32)
                
            if self.image2.shape != self.image1.shape:
                raise ValueError("Images must have the same dimensions")
            
            # Normalize each band
            for i in range(self.image2.shape[0]):
                self.image2[i] = exposure.rescale_intensity(self.image2[i], out_range=(0, 1))
                
        print(f"Images loaded with shape: {self.image1.shape}")
        
    def calculate_ndvi(self, image):
        # Assuming bands are in order: [Blue, Green, Red, NIR, SWIR]
        red = image[2]  # Band 3 is Red
        nir = image[3]  # Band 4 is NIR
        
        denominator = nir + red
        denominator[denominator == 0] = 1e-10
        
        ndvi = (nir - red) / denominator
        return ndvi
    
    def calculate_ndbi(self, image):
        # Assuming bands are in order: [Blue, Green, Red, NIR, SWIR]
        nir = image[3]  # Band 4 is NIR
        swir = image[4] if image.shape[0] > 4 else image[3]  # Use Band 5 (SWIR) if available
        
        denominator = swir + nir
        denominator[denominator == 0] = 1e-10
        
        ndbi = (swir - nir) / denominator
        return ndbi
    
    def detect_changes(self, method='combined', threshold=0.3):
        print("Detecting changes...")
        
        if method == 'ndvi':
            ndvi1 = self.calculate_ndvi(self.image1)
            ndvi2 = self.calculate_ndvi(self.image2)
            diff = np.abs(ndvi2 - ndvi1)
            
        elif method == 'ndbi':
            ndbi1 = self.calculate_ndbi(self.image1)
            ndbi2 = self.calculate_ndbi(self.image2)
            diff = np.abs(ndbi2 - ndbi1)
            
        else:
            ndvi1 = self.calculate_ndvi(self.image1)
            ndvi2 = self.calculate_ndvi(self.image2)
            ndvi_diff = np.abs(ndvi2 - ndvi1)
            
            ndbi1 = self.calculate_ndbi(self.image1)
            ndbi2 = self.calculate_ndbi(self.image2)
            ndbi_diff = np.abs(ndbi2 - ndbi1)
            
            diff = 0.6 * ndbi_diff + 0.4 * ndvi_diff
        
        self.change_mask = (diff > threshold).astype(np.uint8)
        self.change_mask = morphology.closing(self.change_mask, morphology.disk(2))
        self.change_mask = morphology.opening(self.change_mask, morphology.disk(1))
        
        print(f"Change detection completed. Changed pixels: {np.sum(self.change_mask)}")
        
    def extract_change_polygons(self, min_size=100):
        print("Extracting change polygons...")
        
        labeled_mask = label(self.change_mask)
        polygons = []
        
        for region in regionprops(labeled_mask):
            if region.area < min_size:
                continue
            
            polygon = Polygon(region.coords)
            polygons.append(polygon)
        
        gdf = gpd.GeoDataFrame(geometry=polygons, crs=self.crs)
        print(f"Extracted {len(polygons)} change polygons")
        return gdf
    
    def save_results(self, output_raster_path, output_vector_path):
        print("Saving results...")
        
        if self.change_mask is not None:
            output_profile = self.profile.copy()
            output_profile.update(dtype=rasterio.uint8, count=1, nodata=0)
            
            with rasterio.open(output_raster_path, 'w', **output_profile) as dst:
                dst.write(self.change_mask, 1)
            print(f"Raster change mask saved to: {output_raster_path}")
        
        if os.path.exists(output_vector_path):
            os.remove(output_vector_path)
            
        change_polygons = self.extract_change_polygons()
        if not change_polygons.empty:
            change_polygons.to_file(output_vector_path, driver='GeoJSON')
            print(f"Vector change polygons saved to: {output_vector_path}")
        else:
            print("No change polygons to save")
    
    def resize_image(self, image, max_size=1000):
        """Resize large images to prevent memory errors during visualization"""
        if image.shape[1] > max_size or image.shape[2] > max_size:
            scale = max_size / max(image.shape[1], image.shape[2])
            new_height = int(image.shape[1] * scale)
            new_width = int(image.shape[2] * scale)
            resized = np.zeros((image.shape[0], new_height, new_width))
            for i in range(image.shape[0]):
                resized[i] = transform.resize(image[i], (new_height, new_width), preserve_range=True)
            return resized
        return image
    
    def visualize_results(self, save_path="outputs/change_detection_plot.png"):
        """Save visualization instead of showing to prevent memory errors"""
        
        # Resize if images are too large to prevent memory issues
        max_size = 1000  # Maximum dimension for visualization
        
        image1_resized = self.resize_image(self.image1, max_size)
        image2_resized = self.resize_image(self.image2, max_size)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Use resized images for plotting
        rgb1 = np.stack([image1_resized[2], image1_resized[1], image1_resized[0]], axis=-1)
        rgb1 = exposure.rescale_intensity(rgb1, out_range=(0, 1))
        axes[0, 0].imshow(rgb1)
        axes[0, 0].set_title('Time Period 1 (RGB)')
        axes[0, 0].axis('off')
        
        rgb2 = np.stack([image2_resized[2], image2_resized[1], image2_resized[0]], axis=-1)
        rgb2 = exposure.rescale_intensity(rgb2, out_range=(0, 1))
        axes[0, 1].imshow(rgb2)
        axes[0, 1].set_title('Time Period 2 (RGB)')
        axes[0, 1].axis('off')
        
        ndvi1 = self.calculate_ndvi(image1_resized)
        axes[0, 2].imshow(ndvi1, cmap='RdYlGn', vmin=-1, vmax=1)
        axes[0, 2].set_title('Time Period 1 (NDVI)')
        axes[0, 2].axis('off')
        
        ndvi2 = self.calculate_ndvi(image2_resized)
        axes[1, 0].imshow(ndvi2, cmap='RdYlGn', vmin=-1, vmax=1)
        axes[1, 0].set_title('Time Period 2 (NDVI)')
        axes[1, 0].axis('off')
        
        ndbi1 = self.calculate_ndbi(image1_resized)
        axes[1, 1].imshow(ndbi1, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 1].set_title('Time Period 1 (NDBI)')
        axes[1, 1].axis('off')
        
        if self.change_mask is not None:
            # Resize change mask too
            change_mask_resized = transform.resize(
                self.change_mask, 
                (image1_resized.shape[1], image1_resized.shape[2]),
                order=0, preserve_range=True, anti_aliasing=False
            )
            axes[1, 2].imshow(change_mask_resized, cmap='gray')
            axes[1, 2].set_title('Change Mask')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Visualization saved to: {save_path}")

def process_sentinel_data(safe_folder_path, output_folder="data/processed"):
    """Process Sentinel-2 .SAFE folder to extract relevant bands and create stacked image"""
    
    if not os.path.exists(safe_folder_path):
        print(f"Folder not found: {safe_folder_path}")
        return None
    
    # Find the IMG_DATA folder
    img_data_folder = None
    for root, dirs, files in os.walk(safe_folder_path):
        if "IMG_DATA" in dirs:
            img_data_folder = os.path.join(root, "IMG_DATA")
            break
    
    if not img_data_folder:
        print("IMG_DATA folder not found")
        return None
    
    # Look for 10m resolution bands
    resolution_folders = ["R10m", "10m"]
    target_folder = None
    
    for res_folder in resolution_folders:
        potential_folder = os.path.join(img_data_folder, res_folder)
        if os.path.exists(potential_folder):
            target_folder = potential_folder
            break
    
    if not target_folder:
        # Use the main IMG_DATA folder if no resolution subfolder found
        target_folder = img_data_folder
    
    # Find band files
    bands = {}
    band_patterns = {
        'blue': ['*B02*', '*B2*'],
        'green': ['*B03*', '*B3*'],
        'red': ['*B04*', '*B4*'],
        'nir': ['*B08*', '*B8*'],
        'swir': ['*B11*', '*B12*']  # Try both SWIR bands
    }
    
    for band_name, patterns in band_patterns.items():
        for pattern in patterns:
            files = glob.glob(os.path.join(target_folder, pattern + ".jp2"))
            if files:
                bands[band_name] = files[0]
                break
    
    # Check if we found all required bands
    required_bands = ['blue', 'green', 'red', 'nir']
    for band in required_bands:
        if band not in bands:
            print(f"Missing band: {band}")
            # Try to find in other resolutions
            for root, dirs, files in os.walk(safe_folder_path):
                for file in files:
                    if file.endswith('.jp2'):
                        if band == 'blue' and ('B02' in file or 'B2' in file):
                            bands[band] = os.path.join(root, file)
                        elif band == 'green' and ('B03' in file or 'B3' in file):
                            bands[band] = os.path.join(root, file)
                        elif band == 'red' and ('B04' in file or 'B4' in file):
                            bands[band] = os.path.join(root, file)
                        elif band == 'nir' and ('B08' in file or 'B8' in file):
                            bands[band] = os.path.join(root, file)
    
    # Final check for required bands
    for band in required_bands:
        if band not in bands:
            print(f"Could not find required band: {band}")
            return None
    
    # Read the first band to get profile
    with rasterio.open(bands['blue']) as blue:
        blue_data = blue.read(1)
        profile = blue.profile
    
    # Read other bands and resample if necessary
    band_data = {}
    for band_name, band_path in bands.items():
        with rasterio.open(band_path) as src:
            if src.shape == blue_data.shape:
                band_data[band_name] = src.read(1)
            else:
                # Resample to match blue band dimensions
                from rasterio.warp import reproject, Resampling
                data = src.read(1)
                reprojected_data = np.zeros_like(blue_data)
                reproject(
                    data, reprojected_data,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=profile['transform'],
                    dst_crs=profile['crs'],
                    resampling=Resampling.bilinear
                )
                band_data[band_name] = reprojected_data
    
    # Stack all bands in the correct order
    stacked_data = np.stack([
        band_data['blue'],
        band_data['green'], 
        band_data['red'],
        band_data['nir']
    ], axis=0)
    
    # Add SWIR if available
    if 'swir' in band_data:
        stacked_data = np.vstack([stacked_data, band_data['swir'][np.newaxis, :, :]])
    
    # Update profile for the stacked image
    profile.update(count=stacked_data.shape[0], dtype=stacked_data.dtype)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Save the stacked image
    safe_folder_name = os.path.basename(safe_folder_path).replace('.SAFE', '')
    output_path = f"{output_folder}/{safe_folder_name}_stacked.tif"
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        for i in range(stacked_data.shape[0]):
            dst.write(stacked_data[i], i+1)
    
    print(f"Processed and saved: {output_path}")
    return output_path

def find_safe_folders(directory="data/raw"):
    """Find all .SAFE folders in the given directory"""
    safe_folders = []
    for item in os.listdir(directory):
        if item.endswith('.SAFE'):
            safe_folders.append(os.path.join(directory, item))
    return safe_folders

# Main execution
if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    print("Satellite Change Detection System")
    print("=" * 40)
    
    # Look for existing .SAFE folders in data/raw
    safe_folders = find_safe_folders()
    
    if len(safe_folders) >= 2:
        print("Found existing Sentinel-2 data:")
        for i, folder in enumerate(safe_folders):
            print(f"{i+1}. {os.path.basename(folder)}")
        
        # Process the first two folders
        print("\nProcessing the first two images for change detection...")
        image1_path = process_sentinel_data(safe_folders[0])
        image2_path = process_sentinel_data(safe_folders[1])
        
        if image1_path and image2_path:
            print(f"\nUsing processed images:")
            print(f"Time period 1: {image1_path}")
            print(f"Time period 2: {image2_path}")
            
            # Run change detection
            print("\nRunning change detection...")
            
            # Initialize the change detector
            detector = ChangeDetector(image1_path, image2_path)
            
            # Load and preprocess images
            detector.load_images()
            
            # Detect changes using combined method
            detector.detect_changes(method='combined', threshold=0.25)
            
            # Save results
            detector.save_results(
                output_raster_path="outputs/change_mask.tif",
                output_vector_path="outputs/change_polygons.geojson"
            )
            
            # Visualize results (now saves instead of showing)
            detector.visualize_results()
            
            print("Change detection completed successfully!")
            print("Check the 'outputs' folder for results and visualization.")
        else:
            print("Error processing the .SAFE folders")
    else:
        print("Not enough .SAFE folders found in data/raw directory.")
        print("Please place at least two Sentinel-2 .SAFE folders in the data/raw directory.")
        print("Or the code will use sample data for demonstration.")
        
        # Use sample data as fallback
        print("Creating sample images for testing...")
        
        def create_sample_image(width=500, height=500, num_bands=5):
            image = np.zeros((num_bands, height, width), dtype=np.float32)
            
            for i in range(num_bands):
                band = np.random.rand(height, width) * 0.3
                
                y, x = np.ogrid[:height, :width]
                center_y, center_x = height // 2, width // 2
                circle_mask = (y - center_y)**2 + (x - center_x)**2 < (min(height, width) // 4)**2
                band[circle_mask] += 0.4
                
                band[100:150, 200:300] += 0.5
                band[300:400, 100:200] += 0.6
                
                image[i] = band
            
            return image
        
        def save_sample_image(image, path):
            profile = {
                'driver': 'GTiff',
                'dtype': 'float32',
                'nodata': None,
                'width': image.shape[2],
                'height': image.shape[1],
                'count': image.shape[0],
                'crs': rasterio.crs.CRS.from_epsg(4326),
                'transform': rasterio.transform.from_bounds(0, 0, 1, 1, image.shape[2], image.shape[1])
            }
            
            with rasterio.open(path, 'w', **profile) as dst:
                dst.write(image)
        
        sample_image1 = create_sample_image()
        sample_image2 = create_sample_image()
        
        sample_image2[:, 200:300, 350:450] += 0.7
        sample_image2[:, 100:180, 100:180] -= 0.4
        
        image1_path = 'data/raw/sample_image1.tif'
        image2_path = 'data/raw/sample_image2.tif'
        save_sample_image(sample_image1, image1_path)
        save_sample_image(sample_image2, image2_path)
        
        print("Sample images created successfully")
        
        # Run change detection on sample data
        detector = ChangeDetector(image1_path, image2_path)
        detector.load_images()
        detector.detect_changes(method='combined', threshold=0.25)
        detector.save_results("outputs/change_mask.tif", "outputs/change_polygons.geojson")
        detector.visualize_results()