package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"trpc.group/trpc-go/trpc-agent-go-benchmark/summary/trpc-agent-go-impl/evaluation/dataset"
	"trpc.group/trpc-go/trpc-agent-go/model"
)

func TestJudgeAccuracy(t *testing.T) {
	yes, no := true, false
	cases := []*LMECaseResult{
		{Summary: &LMEModeResult{Correct: &yes}},
		{Summary: &LMEModeResult{Correct: &no, Answer: "Not 42"}, Answer: "42"},
		{Summary: &LMEModeResult{JudgeError: "timeout"}},
	}
	got := aggregateLMEMode(cases, lmeModeSummary)
	if got.Graded != 2 || got.Correct != 1 || got.Accuracy == nil || *got.Accuracy != 0.5 {
		t.Fatalf("%+v", got)
	}
	if agg := aggregateLMEMode(cases[2:], lmeModeSummary); agg.Accuracy != nil {
		t.Fatal("missing judgement must not score zero")
	}
}

func TestJudgePrompts(t *testing.T) {
	for _, abs := range []bool{true, false} {
		prompt, err := lmeJudgePrompt("single-session-user", "Q", "A", "H", abs)
		if err != nil || strings.Contains(prompt, "unanswerable") != abs || !strings.Contains(prompt, "Answer yes or no only.") {
			t.Fatalf("prompt: %s", prompt)
		}
	}
}

type fixedLMEJudge struct {
	model.Model
	label  string
	failed bool
}

func (j fixedLMEJudge) GenerateContent(ctx context.Context, request *model.Request) (<-chan *model.Response, error) {
	if j.failed {
		return nil, errors.New("sensitive error body")
	}
	if request.MaxTokens == nil || *request.MaxTokens != 256 {
		panic("unexpected judge budget")
	}
	reason := "stop"
	if j.label == "" {
		reason = "length"
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{Usage: &model.Usage{CompletionTokens: 10}, Choices: []model.Choice{{FinishReason: &reason, Message: model.Message{Content: j.label}}}}
	close(ch)
	return ch, nil
}

func TestLMEAnswerMentionDoesNotOverrideJudge(t *testing.T) {
	q := &dataset.LongMemEvalInstance{QuestionType: "single-session-user", Question: "Where?", Answer: "Rome"}
	for _, tc := range []struct {
		label            string
		correct, missing bool
	}{
		{"no", false, false}, {"Yes.", true, false}, {"", false, true},
		{"yesterday", false, true}, {"yes or no", false, true}, {"nil", false, true},
	} {
		m := &LMEModeResult{Answer: "Not Rome"}
		m.judge(context.Background(), fixedLMEJudge{label: tc.label}, q)
		if (m.Correct == nil) != tc.missing || (m.JudgeError != "") != tc.missing || (!tc.missing && *m.Correct != tc.correct) {
			t.Errorf("label %q: %+v", tc.label, m)
		}
		if m.JudgeUsage.CompletionTokens != 10 || tc.label == "" && m.JudgeFinishReason != "length" {
			t.Errorf("missing usage: %+v", m)
		}
	}
}

func TestRejudgeLME(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "results.json")
	data := []byte(`{"dataset_format":"longmemeval","cases":[{"question_type":"single-session-user","question":"Where?","answer":"Rome","summary":{"answer":"Rome","correct":true},"long_context":{"answer":"UK","judge_error":"timeout"},"summary_ondemand":{"error":"failed"}}]}`)
	if err := os.WriteFile(input, data, 0600); err != nil {
		t.Fatal(err)
	}
	cfg := &appConfig{DatasetPath: input, OutputDir: dir, ModelName: "judge"}
	b := newLongMemEvalBenchmark(cfg)
	ctx := context.Background()
	if b.rejudge(ctx, fixedLMEJudge{}) == nil {
		t.Fatal("must not overwrite input")
	}
	cfg.OutputDir = filepath.Join(dir, "new")
	for _, failed := range []bool{true, false} {
		if err := b.rejudge(ctx, fixedLMEJudge{label: "no", failed: failed}); err != nil {
			t.Fatal(err)
		}
		var got LMEResults
		raw, err := os.ReadFile(filepath.Join(cfg.OutputDir, "results.json"))
		if err != nil || json.Unmarshal(raw, &got) != nil {
			t.Fatalf("read results: %v", err)
		}
		if got.JudgeModel != "judge" || got.OnDemand.Graded != 0 || got.Summary.Correct != 0 || got.Cases[0].Summary.Answer != "Rome" {
			t.Fatal(string(raw))
		}
		if failed && (got.Summary.Graded != 0 || strings.Contains(string(raw), "sensitive")) || !failed && (got.Summary.Graded != 1 || got.LongContext.Graded != 1) {
			t.Fatal(string(raw))
		}
	}
}

func TestAnswerTraceKeepsOnlyLastCompressedRequest(t *testing.T) {
	trace := LMEAnswerTrace{SummaryText: "retained facts"}
	reason := "stop"
	arg := &model.AfterModelArgs{
		Request:  &model.Request{Messages: []model.Message{model.NewUserMessage("first")}},
		Response: &model.Response{Choices: []model.Choice{{FinishReason: &reason}}},
	}
	if res, err := trace.capture(context.Background(), arg); res != nil || err != nil {
		t.Fatal("capture changed the model response")
	}
	arg.Request.Messages[0].Content = "last"
	trace.capture(context.Background(), arg)
	arg.Request.Messages[0].Content = "mutated"
	if trace.FinishReason != "stop" || len(trace.Input) != 1 || trace.Input[0].Content != "last" {
		t.Fatalf("unexpected capture: %+v", trace)
	}
	var full LMEAnswerTrace
	full.capture(context.Background(), arg)
	if len(full.Input) != 0 || full.FinishReason != "stop" {
		t.Fatalf("expected only finish reason: %+v", full)
	}
}
