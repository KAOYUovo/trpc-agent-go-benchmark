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
	"trpc.group/trpc-go/trpc-agent-go/evaluation/evalset"
	"trpc.group/trpc-go/trpc-agent-go/model"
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

func TestSummaryKeepsSearchResultsInToolOrder(t *testing.T) {
	inv := &evalresult.EvalMetricResultPerInvocation{
		ExpectedInvocation: &evalset.Invocation{UserContent: &model.Message{Content: "find files"}},
		ActualInvocation:   &evalset.Invocation{Tools: []*evalset.Tool{{Name: "tool_search", Result: "candidates"}, {Name: "list"}}},
	}
	result := &evaluation.EvaluationResult{EvalCases: []*evaluation.EvaluationCaseResult{{
		EvalCaseResults: []*evalresult.EvalCaseResult{{EvalMetricResultPerInvocation: []*evalresult.EvalMetricResultPerInvocation{inv}}},
	}}}
	turn := BuildSummaryFile(BenchmarkConfig{}, result, nil, 0).Cases[0].Runs[0].Turns[0]
	if turn.Question != "find files" || len(turn.ToolCalls) != 2 || turn.ToolCalls[0].Result != "candidates" || turn.ToolCalls[1].Name != "list" {
		t.Fatalf("trace missing: %+v", turn)
	}
}
