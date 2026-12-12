package main

import (
	"context"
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
	label string
}

func (j fixedLMEJudge) GenerateContent(ctx context.Context, request *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{Choices: []model.Choice{{Message: model.Message{Content: j.label}}}}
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
	} {
		correct, err := judgeLME(context.Background(), fixedLMEJudge{label: tc.label}, q, "Not Rome")
		if correct != tc.correct || (err != nil) != tc.missing {
			t.Errorf("label %q: %t %v", tc.label, correct, err)
		}
	}
}
