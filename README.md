# CivicRoute

**Computer vision and geospatial routing for civic grievance reporting**

CivicRoute helps citizens report public infrastructure issues by identifying the defect in a photograph, resolving its location and recommending the relevant administrative authority. It generates a ready-to-copy grievance draft and directs the citizen to the appropriate government portal.

**Live:** [Try CivicRoute](https://civicroute-bmbff3amzasqqopecqmnsy.streamlit.app/)

[Model evaluation](#model-evaluation) · [Run locally](#getting-started)

## Motivation

Citizens often encounter potholes, garbage accumulation and other infrastructure issues while travelling or outside their own locality. Identifying the responsible department, locating its grievance portal and preparing a complaint can discourage people from reporting these problems.

CivicRoute reduces this friction by combining object detection, geospatial data and deterministic administrative routing. Its goal is to make reporting easier and encourage civic responsibility.

## Key features

- **CPU-based defect detection:** Fine-tuned YOLO26n model deployed through ONNX Runtime.
- **Flexible location acquisition:** EXIF GPS, browser geolocation, address search, an interactive map pin or manual address entry.
- **Administrative and road resolution:** Nominatim reverse geocoding and Overpass road-geometry queries.
- **Jurisdiction-aware routing:** Highway, municipal corporation and statewide urban/rural rules for Odisha and Madhya Pradesh.
- **Human-in-the-loop confirmation:** Manual selection for uncertain predictions, ambiguous road classifications and unavailable location services.
- **Grievance generation:** A short complaint of up to 450 characters, a formal letter, portal links and relevant helpline information.

## How it works

1. Upload a JPEG, PNG or WebP photograph.
2. CivicRoute validates the upload, extracts available EXIF GPS metadata and detects the issue.
3. Confirm the photo's location. If GPS is unavailable, use **I just took this photo here** while at the defect site, search an address, select a map pin or enter location details manually.
4. The geospatial module resolves the administrative region and nearby road classification. If necessary, confirm the defect category or the actual road.
5. The routing engine recommends a government authority and prepares complaint drafts.
6. Review the draft, copy the text and submit the grievance through the recommended portal.

## System architecture

```mermaid
flowchart TD
    A["Citizen photo upload — app.py"] --> B["Image validation"]
    B --> C["EXIF GPS extraction"]
    B --> D["YOLO26n ONNX inference"]
    C --> E["Location selection"]
    E --> F["Nominatim + Overpass"]
    E --> M["Manual jurisdiction"]
    F --> G["GeoResolutionResult"]
    M --> G
    D --> H["VisionPredictionResult"]
    G --> I["Administrative routing and validation"]
    H --> I
    T["taxonomy.json"] --> I
    I --> J["ActionBlueprint"]
    J --> K["User confirmation or grievance handoff"]
```

The Streamlit application validates the upload, extracts EXIF metadata and runs vision inference before resolving the selected location. The citizen can review the generated complaint and submit it through the recommended portal.

### Core processing

| Component | Responsibility |
| --- | --- |
| `core/image_safety.py` | 10 MiB payload limit, format allowlist, 25 MP pixel limit and safe decoding |
| `core/exif_gps.py` | Parse EXIF GPS rationals, convert degrees/minutes/seconds to decimal degrees and validate coordinate bounds |
| `ui/capture_location.py` | Permission-based browser geolocation with high-accuracy request and a 10-second timeout |
| `core/vision_engine.py` | Letterbox preprocessing, ONNX CPU inference, output decoding and confidence checks |
| `core/geo_router.py` | Forward/reverse geocoding, administrative classification, road matching, caching and rate limiting |
| `core/dossier_generator.py` | Routing precedence, validation, manual confirmation and template-based complaint generation |
| `config/taxonomy.json` | Supported classes, confidence threshold, jurisdiction rules, portal mappings and privacy information |

## Geospatial and administrative routing

Nominatim converts addresses into candidate coordinates and coordinates into administrative details. Urban/rural classification uses address-field heuristics such as municipality, town and village.

Overpass retrieves road geometries and references within a **25-metre radius**. Regular expressions identify NH, SH and MDR references, while point-to-line-segment distances rank nearby road candidates. Service and residential roads are classified as local-road candidates. If both a highway and a local road are detected near a pothole, the application asks the citizen which road contains the defect.

### Routing precedence

| Priority | Condition | Recommended route |
| --- | --- | --- |
| 1 | Pothole on a confirmed NH | NHAI / RajmargYatra |
| 1 | Pothole on a confirmed SH or MDR | State PWD |
| 2 | Eligible urban location in Bhubaneswar or Indore | BMC / IMC grievance portal |
| 3 | Other urban location in Odisha or Madhya Pradesh | SUJOG Odisha PGR / MP e-Nagarpalika |
| 3 | Rural location in either supported state | Jana Sunani Odisha / MP CM Helpline 181 |
| Fallback | Other states | CPGRAMS and Swachhata-MoHUA links |

## Computer vision

The detection model is a fine-tuned **Ultralytics YOLO26n**, exported to ONNX for CPU deployment.

| Class ID | Model category |
| ---: | --- |
| 0 | Pothole |
| 1 | Garbage pile |
| 2 | Street light |
| 3 | Open drain / manhole |

### Image processing

- Apply EXIF orientation and convert to RGB.
- Resize using bilinear interpolation while preserving aspect ratio, with grey padding to 640 × 640 pixels.
- Normalize pixel values to the range 0–1, convert to float32 and rearrange HWC to NCHW.
- Run the model using a contiguous `[1, 3, 640, 640]` tensor.
- Decode the recorded `[1, 1000, 6]` ONNX output into classes, scores and bounding boxes, mapping boxes back to the original image coordinates.

Detections below 0.15 are filtered out. The highest-confidence detection is used for routing when its confidence is at least 0.60. Lower confidence, missing detections or an unavailable model trigger manual category selection.

### Dataset preparation and fine-tuning

Four Roboflow datasets were collected for the supported categories. The dataset builder remaps source labels to a common four-class taxonomy, clips invalid bounding-box coordinates, converts segmentation polygons to boxes where applicable and excludes unusable positive annotations.

The default split is 70% training, 20% validation and 10% test, with a fixed seed of 42 and grouping by the first object class per image. The training script uses transfer learning from pretrained YOLO26n weights.

| Training setting | Configuration |
| --- | --- |
| Maximum epochs | 50 |
| Batch size | 16 |
| Image size | 640 × 640 |
| Early-stopping patience | 15 epochs |
| Augmentation | HSV colour variation, horizontal flipping, mosaic |
| Mosaic schedule | Disabled for the final 10 epochs |
| Export | ONNX, opset 17, static input, graph simplification, NMS-free head |

The best validation checkpoint is evaluated and exported as `models/yolo26n_civic.onnx`. The exported artifact is approximately **9.41 MiB**. The export script verifies the output tensor format and performs a sample-image detection-count comparison with PyTorch.

## Model evaluation

Recorded validation metrics from [eval_report.json](docs/eval/eval_report.json):

| Metric | Fine-tuned YOLO26n |
| --- | ---: |
| Precision | 91.66% |
| Recall | 86.96% |
| mAP@50 | 91.71% |
| mAP@50:95 | 62.14% |

| Class | AP@50 |
| --- | ---: |
| Pothole | 80.99% |
| Garbage pile | 90.00% |
| Street light | 98.89% |
| Open drain / manhole | 96.96% |

### Failure handling

| Scenario | Application behaviour |
| --- | --- |
| Invalid or oversized image | Reject the upload |
| Missing or invalid EXIF GPS | Offer alternative location input |
| Denied device-location permission | Offer map or address selection |
| Low confidence, no detection or unavailable model | Request manual defect selection |
| Nearby highway and local road | Request road confirmation for potholes |
| Nominatim unavailable | Request state and urban/rural tier manually |
| Overpass unavailable | Preserve administrative information, default to local road and flag the degraded result |
| Unsupported defect or region | Provide applicable grievance fallback information |

## Technology stack

**Application:** Python, Streamlit, Folium, streamlit-folium  
**Machine learning:** Ultralytics YOLO26n, PyTorch (training), ONNX Runtime (inference), NumPy, Pillow  
**Geospatial services:** OpenStreetMap, Nominatim, Overpass, Requests  
**Testing:** pytest

## Getting started

Python 3.12 is recommended.

```bash
git clone https://github.com/Somya-Patidar/civicroute.git
cd civicroute
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The ONNX model should be located at `models/yolo26n_civic.onnx`. Deployed browser geolocation requires HTTPS and user permission.

### Training, benchmarking and testing

```bash
python -m pip install ultralytics
python -m training.merge_datasets --init-manifest dataset_manifest.json
```

Configure the manifest with the actual downloaded YOLO datasets and class mappings, then run:

```bash
python -m training.merge_datasets --manifest dataset_manifest.json --output datasets/civic_merged
python -m training.train_and_eval_colab --data datasets/civic_merged/civic_dataset.yaml --output-dir artifacts --device 0
```

Copy the exported ONNX file into `models/`. Run the benchmark and tests from the repository root:

```bash
python -m training.benchmark_cpu --model models/yolo26n_civic.onnx
python -m pytest
```

## Repository structure

```text
civicroute/
├── app.py                   # Application orchestration
├── core/
│   ├── image_safety.py
│   ├── exif_gps.py
│   ├── vision_engine.py
│   ├── geo_router.py
│   └── dossier_generator.py
├── ui/
│   ├── components.py
│   └── capture_location.py
├── config/taxonomy.json
├── models/yolo26n_civic.onnx
├── training/                # Data preparation, training, benchmarking
├── docs/eval/               # Evaluation report, curves, confusion matrix
├── tests/
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

## Privacy and limitations

CivicRoute processes images on the application server using temporary in-memory state. It has no persistent user or credential database. Confirmed coordinates and submitted address queries are shared with OpenStreetMap services. Grievances are reviewed and submitted by the citizen.

Current limitations include GPS inaccuracies, heuristic administrative classification, limited state coverage and possible differences between road classification and actual ownership. Independent evaluation of the defect categories, including faulty street lights, and authoritative road ownership datasets would improve reliability. Larger deployments could benefit from distributed caching and dedicated geospatial infrastructure.

CivicRoute is an independent project. Verify the recommended authority and portal information before submitting.

## Acknowledgements

- [Ultralytics](https://docs.ultralytics.com/) — object detection and model training
- [Roboflow](https://roboflow.com/) — dataset sources
- [ONNX Runtime](https://onnxruntime.ai/) — CPU inference
- © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) — map and geographic data

