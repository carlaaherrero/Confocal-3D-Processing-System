# CONFOCAL 3D PROCESSING SYSTEM

**Confocal 3D Processing System** is a Python-based software pipeline designed for the efficient processing and spatial analysis of **large three-dimensional confocal microscopy datasets**.

The system addresses one of the major challenges associated with whole-organ confocal microscopy: the computational limitations involved in processing image volumes that can reach several gigabytes in size. Rather than processing the original high-resolution dataset directly, the proposed workflow generates an optimized low-resolution representation that enables efficient image analysis while preserving the spatial correspondence with the original data.

This strategy allows automatic segmentation, extraction of high-resolution image crops, quantitative analysis using external tools, and the subsequent spatial reconstruction of the extracted measurements over the complete organ.

The software was developed as part of a **Master's Thesis in Biomedical Engineering** at the **University of Alicante**, in collaboration with the **Advanced Optical Microscopy Unit of the Instituto de Salud Carlos III (ISCIII)**.

---

# PIPELINE OVERVIEW

```text
Large 3D Confocal Dataset
          ↓
Low-Resolution Volume Generation
          ↓
Automatic 3D Segmentation
          ↓
High-Resolution Crop Extraction
          ↓
External Quantitative Analysis
          ↓
Spatial Reconstruction
          ↓
Whole-Organ 3D Feature Maps
```

The complete workflow is implemented through **two complementary desktop applications**, each responsible for a different stage of the processing pipeline.

---

# APPLICATIONS

## Confocal 3D Analyzer

This application performs the preprocessing of large confocal microscopy datasets and prepares them for downstream quantitative analysis.

### Main functionalities

- Resolution optimization of large confocal datasets.
- Generation of low-resolution OME-TIFF volumes.
- Automatic three-dimensional segmentation.
- Binary mask generation.
- Connected component labeling.
- Extraction of individual high-resolution 3D crops.
- Metadata generation.
- CSV export.
- Support for externally generated segmentation masks.

---

## Crop Feature Maps Builder

This application reconstructs quantitative information obtained from external analyses and maps it back to its original spatial location.

### Main functionalities

- Import of quantitative feature tables.
- Automatic feature assignment.
- Spatial reconstruction of extracted measurements.
- Generation of three-dimensional feature maps.
- Export of multichannel OME-TIFF volumes.
- PNG visualization export.
- Metadata generation.

---

# HOW THE PIPELINE WORKS

Instead of processing the original confocal dataset directly, the proposed strategy first generates a computationally optimized low-resolution representation.

Automatic segmentation is performed on this optimized volume, significantly reducing memory requirements and computational time while preserving the spatial relationship with the original high-resolution data.

Once segmented, each detected object is automatically extracted from the original dataset at full resolution. Quantitative measurements obtained from these crops can subsequently be mapped back to their original spatial location, allowing the generation of whole-organ three-dimensional feature maps.

---

# GENERATED OUTPUTS

| Confocal 3D Analyzer | Crop Feature Maps Builder |
|-----------------------|---------------------------|
| Low-resolution OME-TIFF | Whole-organ feature maps |
| Binary mask | Multichannel OME-TIFF |
| CSV crops tables | PNG visualizations |
| High-resolution crops | CSV feature tables |
| Metadata | Metadata |

---

# HOW TO USE

1. Download the latest executables from the **Releases** section.
2. Launch the desired application.
3. Configure the input and output folders.
4. Adjust the processing parameters.
5. Run the analysis.
6. Perform quantitative analysis on the extracted image crops.
7. Import the generated measurements into the **Crop Feature Maps Builder** to reconstruct the feature maps.

---

# PROJECT FILES

- `confocal_analysis_app.py`: Graphical user interface for the Confocal 3D Analyzer.
- `confocal_analysis_processor.py`: Core processing and segmentation pipeline.
- `feature_maps_app.py`: Graphical user interface for the Crop Feature Maps Builder.
- `feature_maps_processor.py`: Spatial reconstruction and feature mapping algorithms.
- `assets/`: Icons and graphical resources.
- `*.spec`: PyInstaller configuration files.

---

# AUTHOR

**Carla Herrero Serra**

Master's Thesis – Biomedical Engineering

University of Alicante

2026
