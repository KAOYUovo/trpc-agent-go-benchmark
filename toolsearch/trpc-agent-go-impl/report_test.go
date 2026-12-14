//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package main

import (
	"testing"

	"trpc.group/trpc-go/trpc-agent-go/evaluation"
	"trpc.group/trpc-go/trpc-agent-go/evaluation/evalresult"
)

func TestSummaryDistinguishesExecutionErrorFromWrongTool(t *testing.T) {
	result := &evaluation.EvaluationResult{EvalCases: []*evaluation.EvaluationCaseResult{{
		EvalCaseResults: []*evalresult.EvalCaseResult{
			{FinalEvalStatus: "failed", ErrorMessage: "request failed"},
			{FinalEvalStatus: "failed"},
		},
	}}}
	runs := BuildSummaryFile(BenchmarkConfig{}, result, nil, 0).Cases[0].Runs
	if !runs[0].ExecutionError || runs[1].ExecutionError {
		t.Fatalf("unexpected error classification: %+v", runs)
	}
}
