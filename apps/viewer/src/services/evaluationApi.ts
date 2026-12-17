import type { EvaluationRunRequest } from "../types";
import type { UiPreferences } from "../utils/uiPreferences";

import {
  fetchDelineationStrategies as fetchDelineationStrategiesFromApi,
  fetchEvaluation as fetchEvaluationFromApi,
  fetchEvaluationRunTest as fetchEvaluationRunTestFromApi,
  fetchEvaluationAgents as fetchEvaluationAgentsFromApi,
  fetchEvaluationCells as fetchEvaluationCellsFromApi,
  fetchEvaluationCost as fetchEvaluationCostFromApi,
  fetchDatasetSplits as fetchDatasetSplitsFromApi,
  fetchEvaluationDatasets as fetchEvaluationDatasetsFromApi,
  fetchEvaluationCoverage as fetchEvaluationCoverageFromApi,
  uploadEvaluationDataset as uploadEvaluationDatasetFromApi,
  proposeDatasetSplit as proposeDatasetSplitFromApi,
  resolveEvaluationSplits as resolveEvaluationSplitsFromApi,
  saveDatasetSplit as saveDatasetSplitFromApi,
  fetchEvaluationJudge as fetchEvaluationJudgeFromApi,
  fetchEvaluationPlan as fetchEvaluationPlanFromApi,
  fetchEvaluationSetup as fetchEvaluationSetupFromApi,
  fetchEvaluationTests as fetchEvaluationTestsFromApi,
  fetchEvaluations as fetchEvaluationsFromApi,
  fetchUiPreferences as fetchUiPreferencesFromApi,
  putEvaluationSetup as putEvaluationSetupFromApi,
  saveUiPreferences as saveUiPreferencesFromApi,
  startEvaluation as startEvaluationFromApi,
} from "./api";

export async function fetchEvaluationTests() {
  return fetchEvaluationTestsFromApi();
}

export async function fetchEvaluationDatasets() {
  return fetchEvaluationDatasetsFromApi();
}

export async function fetchEvaluationCoverage(kb: string, datasets: string[]) {
  return fetchEvaluationCoverageFromApi(kb, datasets);
}

export async function uploadEvaluationDataset(file: File) {
  return uploadEvaluationDatasetFromApi(file);
}

export async function fetchDatasetSplits(dataset: string) {
  return fetchDatasetSplitsFromApi(dataset);
}

export async function proposeDatasetSplit(dataset: string, column: string, heldOutValues: string[]) {
  return proposeDatasetSplitFromApi(dataset, column, heldOutValues);
}

export async function saveDatasetSplit(
  dataset: string,
  body: { tune: string[]; held_out: string[]; made_from?: { column: string; held_out_values: string[] } | null; note?: string },
) {
  return saveDatasetSplitFromApi(dataset, body);
}

export async function resolveEvaluationSplits(splits: Record<string, string | null>) {
  return resolveEvaluationSplitsFromApi(splits);
}

export async function fetchEvaluationCells(delineator?: string) {
  return fetchEvaluationCellsFromApi(delineator);
}

export async function fetchEvaluationPlan(body: EvaluationRunRequest) {
  return fetchEvaluationPlanFromApi(body);
}

export async function fetchEvaluationAgents() {
  return fetchEvaluationAgentsFromApi();
}

export async function fetchEvaluationSetup() {
  return fetchEvaluationSetupFromApi();
}

export async function putEvaluationSetup(body: {
  agents: Record<string, { version: string; model: string }>;
  delineator?: string | null;
  reasoning?: boolean;
  preclose_enabled?: boolean;
  dataset_namespace?: string;
  cohort_record_ids?: string[];
  execution_profile?: string;
  split_id?: string | null;
  split_fingerprint?: string | null;
}) {
  return putEvaluationSetupFromApi(body);
}

export async function fetchEvaluationCost() {
  return fetchEvaluationCostFromApi();
}

export async function fetchEvaluations(kb?: string) {
  return fetchEvaluationsFromApi(kb);
}

export async function fetchEvaluation(folder: string) {
  return fetchEvaluationFromApi(folder);
}

export async function fetchEvaluationRunTest(folder: string, signalId: string) {
  return fetchEvaluationRunTestFromApi(folder, signalId);
}

export async function fetchEvaluationJudge(folder: string) {
  return fetchEvaluationJudgeFromApi(folder);
}

export async function fetchDelineationStrategies() {
  return fetchDelineationStrategiesFromApi();
}

export async function fetchUiPreferences() {
  return fetchUiPreferencesFromApi();
}

export async function saveUiPreferences(updates: Partial<UiPreferences>) {
  return saveUiPreferencesFromApi(updates);
}

export async function startEvaluation(body: EvaluationRunRequest) {
  return startEvaluationFromApi(body);
}
