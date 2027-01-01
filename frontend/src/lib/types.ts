export type ModuleType = "kidney" | "spine";
export type SeverityLevel = "normal" | "mild" | "moderate" | "severe";

export interface FindingItem {
  label: string;
  title: string;
  location: string;
  confidence: number;
  severity: SeverityLevel;
  detail: string;
}

export interface KidneyRegion {
  id: string;
  laterality: string;
  max_diameter_mm: number;
  area_mm2: number;
  area_px: number;
  bbox: [number, number, number, number];
  centroid_px: [number, number];
  estimated_hu: number;
  confidence: number;
}

export interface GroundTruthValidation {
  dice_score: number;
  iou_score: number;
  pred_diameter_mm: number;
  gt_diameter_mm: number;
  diameter_error_mm: number;
  gt_area_px: number;
  pred_area_px: number;
}

export interface KidneyMeasurements {
  num_regions: number;
  max_diameter_mm: number;
  total_area_mm2: number;
  primary_location: string;
  estimated_hu_primary: number | null;
  pixel_spacing_mm: number;
  active_segmentation_pathway?: string;
  class_probabilities: Record<string, number>;
  regions: KidneyRegion[];
  ground_truth_validation?: GroundTruthValidation | null;
}

export interface SpineDiscResult {
  level: string;
  level_ord: number;
  center_px: [number, number];
  bbox: [number, number, number, number];
  canal_x: number;
  disc_height_mm: number;
  height_ratio: number;
  t2_signal_norm: number;
  posterior_protrusion_mm: number;
  canal_ap_mm: number;
  canal_ratio: number;
  endplate_irregularity: number;
  pfirrmann_grade: number;
  pfirrmann_confidence: number;
  disc_bulging: boolean;
  disc_herniation: boolean;
  disc_narrowing: boolean;
  spondylolisthesis: boolean;
  modic_change: boolean;
  lee_stenosis_grade: number;
  lee_label: string;
  lee_confidence: number;
  severity: SeverityLevel;
  flags: string[];
}

export interface SpineMeasurements {
  sequence: string;
  most_affected_level: string;
  peak_pfirrmann_grade: number;
  peak_lee_stenosis_grade: number;
  min_canal_ap_mm: number;
  num_herniated_levels: number;
  num_bulging_levels: number;
  pixel_spacing_mm: number;
  discs: SpineDiscResult[];
}

export interface StudyRecord {
  id: string;
  module: ModuleType;
  patient_id: string;
  patient_age: string;
  patient_sex: string;
  filename: string;
  file_format: string;
  modality: string;
  source_dataset: string;
  original_url: string;
  overlay_url: string | null;
  mask_url: string | null;
  gt_mask_url: string | null;
  slices: string[];
  summary_label: string;
  severity: SeverityLevel;
  confidence: number;
  pixel_spacing_mm: number;
  calibration_source: string;
  findings: FindingItem[];
  measurements: KidneyMeasurements | SpineMeasurements | Record<string, unknown>;
  model_version: string;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface SampleItem {
  id: string;
  module: ModuleType;
  source: string;
  title: string;
  ground_truth_label: string;
  modality: string;
  pixel_spacing_mm: number;
  image_url: string;
  mask_url: string | null;
  has_ground_truth_mask: boolean;
  original_filename: string;
  description: string;
}

export interface DashboardSummary {
  totals: {
    total_scans: number;
    kidney_scans: number;
    spine_scans: number;
    flagged_findings: number;
    severe_findings: number;
  };
  severity_distribution: { name: string; count: number; color: string }[];
  module_distribution: { name: string; count: number; color: string }[];
  models: {
    kidney: {
      status: string;
      classifier_arch: string;
      classifier_accuracy: number | null;
      classifier_f1: number | null;
      segmenter_arch: string;
      segmenter_dice: number | null;
      segmenter_iou: number | null;
      version: string;
    };
    spine: {
      status: string;
      grader_arch: string;
      lee_kappa: number | null;
      herniation_auc: number | null;
      pfirrmann_kappa: number | null;
      cohort_patients: number;
      cohort_discs: number;
      version: string;
    };
  };
  recent_studies: StudyRecord[];
}
