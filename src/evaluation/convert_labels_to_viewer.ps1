# Convert processed label JSON files to Graph Visualizer JSON_Interface format.
# Run from anywhere: powershell -File convert_labels_to_viewer.ps1

$ErrorActionPreference = "Stop"

function Slug([string]$text) {
    $s = ($text.ToLower() -replace "[^a-z0-9]+", "_").Trim("_")
    if ([string]::IsNullOrWhiteSpace($s)) { return "item" }
    return $s
}

function Text($value) {
    if ($null -eq $value) { return $null }
    if ($value -is [bool]) { if ($value) { return "true" } else { return "false" } }
    $t = [string]$value
    if ([string]::IsNullOrWhiteSpace($t)) { return $null }
    $low = $t.Trim().ToLower()
    if ($low -in @("nan", "none", "null")) { return $null }
    return $t.Trim()
}

function Diagnosis($label, $group, $id) {
    $item = [ordered]@{ id = $(if ($id) { $id } else { Slug $label }); label = $label }
    if ($group) { $item.group = $group }
    return $item
}

function Convert-Ludb($raw) {
    $subject = [ordered]@{}
    $age = Text $raw.age
    $sex = Text $raw.sex
    if ($age) { $subject.age = $age }
    if ($sex) { $subject.sex = $sex }
    $diagnoses = @()
    $dx = $raw.diagnoses
    if ($dx -is [System.Collections.IDictionary] -or ($dx.PSObject.Properties.Name -contains "Rhythm")) {
        foreach ($prop in $dx.PSObject.Properties) {
            $vals = $prop.Value
            if ($null -eq $vals) { continue }
            foreach ($v in @($vals)) {
                $lab = Text $v
                if ($lab) { $diagnoses += Diagnosis $lab $prop.Name $null }
            }
        }
    } elseif ($dx -is [System.Array]) {
        foreach ($item in $dx) {
            $lab = Text $item.label
            if ($lab) { $diagnoses += Diagnosis $lab (Text $item.group) (Text $item.id) }
        }
    }
    $delin = $raw.delineation
    if ($null -eq $delin) { $delin = [ordered]@{} }
    return [ordered]@{
        dataset = "ludb"
        record_id = [string]$raw.record_id
        fs = [int]$raw.fs
        n_samples = [int]$raw.n_samples
        channels = @($raw.channels)
        subject = $subject
        diagnoses = @($diagnoses)
        delineation = $delin
        regions = @()
        events = @()
        territories = @()
    }
}

function Convert-Ptbxl($raw) {
    $sex = Text $raw.sex_label
    if (-not $sex) {
        if ($raw.sex -eq 0) { $sex = "male" }
        elseif ($raw.sex -eq 1) { $sex = "female" }
        else { $sex = Text $raw.sex }
    }
    $subject = [ordered]@{}
    foreach ($pair in @(
        @{ k = "age"; v = $raw.age },
        @{ k = "sex"; v = $sex },
        @{ k = "report"; v = $raw.report },
        @{ k = "heart_axis"; v = $raw.heart_axis },
        @{ k = "infarct_stage"; v = $raw.infarction_stadium1 },
        @{ k = "infarct_stage_2"; v = $raw.infarction_stadium2 },
        @{ k = "human_validated"; v = $raw.validated_by_human }
    )) {
        $t = Text $pair.v
        if ($t) { $subject[$pair.k] = $t }
    }
    $diagnoses = @()
    foreach ($pair in @(
        @{ g = "superclass"; vals = $raw.diagnostic_superclasses },
        @{ g = "subclass"; vals = $raw.diagnostic_subclasses },
        @{ g = "diagnostic"; vals = $raw.diagnostic_codes },
        @{ g = "form"; vals = $raw.form_codes },
        @{ g = "rhythm"; vals = $raw.rhythm_codes }
    )) {
        foreach ($v in @($pair.vals)) {
            $lab = Text $v
            if ($lab) { $diagnoses += Diagnosis $lab $pair.g $lab }
        }
    }
    if ($raw.scp_codes) {
        foreach ($prop in $raw.scp_codes.PSObject.Properties) {
            $lab = Text $prop.Name
            if (-not $lab) { continue }
            $item = Diagnosis $lab "SCP" $lab
            $lik = Text $prop.Value
            if ($lik -and [double]$lik -gt 0) { $item.likelihood = $lik }
            $diagnoses += $item
        }
    }
    return [ordered]@{
        dataset = "ptb_xl"
        record_id = [string]$raw.record_id
        fs = [int]$raw.fs
        n_samples = [int]$raw.n_samples
        channels = @($raw.channels)
        subject = $subject
        diagnoses = @($diagnoses)
        delineation = [ordered]@{}
        regions = @()
        events = @()
        territories = @()
    }
}

function SecToSample($seconds, $fs, $nSamples) {
    if ($null -eq $seconds) { return $null }
    try { $s = [int][math]::Round([double]$seconds * [double]$fs) } catch { return $null }
    if ($s -lt 0) { return 0 }
    if ($s -gt $nSamples) { return [int]$nSamples }
    return $s
}

function Convert-Staff($raw) {
    $fs = [int]$raw.fs
    $n = [int]$raw.n_samples
    $subject = [ordered]@{}
    foreach ($pair in @(
        @{ k = "age"; v = $raw.age },
        @{ k = "sex"; v = $raw.sex }
    )) {
        $t = Text $pair.v
        if ($t) { $subject[$pair.k] = $t }
    }
    foreach ($line in @($raw.header_comments)) {
        $s = [string]$line
        if ($s -notmatch ":") { continue }
        $parts = $s.Split(":", 2)
        $key = $parts[0].Trim().ToLower() -replace "\s+", "_"
        $val = $parts[1].Trim()
        if ($key -and $val -and -not $subject.Contains($key)) { $subject[$key] = $val }
    }
    $events = @()
    $i = 0
    foreach ($ev in @($raw.events)) {
        $lab = Text $ev.label
        if (-not $lab -or $null -eq $ev.sample) { continue }
        $events += [ordered]@{ id = "event-$i"; label = $lab; sample = [int]$ev.sample }
        $i++
    }
    $regions = @()
    $territories = @()
    $usedInflation = $false
    $idx = 0
    foreach ($inf in @($raw.inflations)) {
        $slot = Text $inf.phase_slot
        if (-not $slot) { $slot = "bi$($idx+1)" }
        $start = SecToSample $inf.d0_s $fs $n
        if ($null -eq $start -or $null -eq $inf.d1_s) { $idx++; continue }
        $infEnd = SecToSample ([double]$inf.d0_s + [double]$inf.d1_s) $fs $n
        if ($null -ne $infEnd -and $infEnd -gt $start) {
            $usedInflation = $true
            $regions += [ordered]@{
                id = "$(Slug $slot)-inflation"
                label = "balloon inflation"
                start_sample = $start
                end_sample = $infEnd
                leads = $null
                group = "procedure"
            }
            if ($null -ne $inf.d2_s) {
                $recEnd = SecToSample ([double]$inf.d0_s + [double]$inf.d1_s + [double]$inf.d2_s) $fs $n
                if ($null -ne $recEnd -and $recEnd -gt $infEnd) {
                    $regions += [ordered]@{
                        id = "$(Slug $slot)-recovery"
                        label = "balloon recovery"
                        start_sample = $infEnd
                        end_sample = $recEnd
                        leads = $null
                        group = "procedure"
                    }
                }
            }
            $artery = Text $inf.occluded_artery
            if ($artery) {
                $t = [ordered]@{
                    id = "$(Slug $slot)-$(Slug $artery)"
                    artery = $artery.ToUpper()
                    start_sample = $start
                    end_sample = $infEnd
                }
                $rawA = Text $inf.occluded_artery_raw
                if ($rawA) { $t.label = $rawA }
                $territories += $t
            }
        }
        $idx++
    }
    $skip = @()
    if ($usedInflation) { $skip = @("inflation", "pre_inflation", "post_inflation") }
    $si = 0
    foreach ($seg in @($raw.segments)) {
        $name = Text $seg.name
        if (-not $name) { $name = "segment-$si" }
        if ($skip -contains $name) { $si++; continue }
        $st = $seg.start; $en = $seg.end
        if ($null -eq $st -or $null -eq $en) { $si++; continue }
        $st = [int]$st; $en = [int]$en
        if ($en -le $st) { $si++; continue }
        if ($name -eq "full_recording" -and $st -eq 0 -and $en -ge $n) { $si++; continue }
        $regions += [ordered]@{
            id = "segment-$(Slug $name)-$si"
            label = ($name -replace "_", " ")
            start_sample = $st
            end_sample = $en
            leads = $null
            group = "segment"
        }
        $si++
    }
    return [ordered]@{
        dataset = "staff_iii"
        record_id = [string]$raw.record_id
        fs = $fs
        n_samples = $n
        channels = @($raw.channels)
        subject = $subject
        diagnoses = @()
        delineation = [ordered]@{}
        regions = @($regions)
        events = @($events)
        territories = @($territories)
    }
}

function AlreadyViewer($raw) {
    return ($null -ne $raw.subject) -and ($raw.diagnoses -is [System.Array]) -and ($raw.regions -is [System.Array]) -and (-not $raw.inflations) -and (-not $raw.scp_codes)
}

function Convert-One($raw) {
    if (AlreadyViewer $raw) { return $raw }
    $ds = [string]$raw.dataset
    if ($ds -eq "ludb" -or $raw.delineation) { return Convert-Ludb $raw }
    if ($ds -eq "staff_iii" -or $raw.inflations -or $raw.events) { return Convert-Staff $raw }
    if ($ds -eq "ptb_xl" -or $raw.scp_codes) { return Convert-Ptbxl $raw }
    return $raw
}

function Write-Json($path, $obj) {
    $json = $obj | ConvertTo-Json -Depth 30
    [System.IO.File]::WriteAllText($path, $json + "`n", [System.Text.UTF8Encoding]::new($false))
}

$evalRoot = if ($env:ECG_EVAL_PROCESSED) { $env:ECG_EVAL_PROCESSED } else { Join-Path $PSScriptRoot "..\..\data\evaluation\processed" }
$gvRoot = if ($env:ECG_VIEWER_PROCESSED) { $env:ECG_VIEWER_PROCESSED } else { Join-Path $PSScriptRoot "..\..\data\viewer_processed" }

foreach ($name in @("ludb", "ptb_xl", "staff_iii")) {
    $dir = Join-Path $evalRoot "$name\labels"
    $n = 0
    Get-ChildItem $dir -Filter *.json | ForEach-Object {
        $raw = Get-Content $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
        $converted = Convert-One $raw
        Write-Json $_.FullName $converted
        $gvLabels = Join-Path $gvRoot "$name\labels"
        if (Test-Path (Split-Path $gvLabels)) {
            New-Item -ItemType Directory -Force -Path $gvLabels | Out-Null
            Write-Json (Join-Path $gvLabels $_.Name) $converted
        }
        $n++
    }
    Write-Output "$name wrote $n files"
}
