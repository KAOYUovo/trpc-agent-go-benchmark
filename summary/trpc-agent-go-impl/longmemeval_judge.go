//
// Tencent is pleased to support the open source community by making
// trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//

package main

import (
	"context"
	"fmt"
	"strings"

	"trpc.group/trpc-go/trpc-agent-go-benchmark/summary/trpc-agent-go-impl/evaluation/dataset"
	"trpc.group/trpc-go/trpc-agent-go/model"
)

// Mirror xiaowu0162/LongMemEval src/evaluation/evaluate_qa.py. Use the
// configured model, recording transport failures separately from "no".
func judgeLME(ctx context.Context, judge model.Model, q *dataset.LongMemEvalInstance, answer string) (bool, error) {
	prompt, err := lmeJudgePrompt(q.QuestionType, q.Question, q.Answer, answer, strings.Contains(q.QuestionID, "_abs"))
	if err != nil {
		return false, err
	}
	responses, err := judge.GenerateContent(ctx, &model.Request{
		Messages:         []model.Message{model.NewUserMessage(prompt)},
		GenerationConfig: model.GenerationConfig{Temperature: float64Ptr(0), MaxTokens: intPtr(10)},
	})
	if err != nil {
		return false, err
	}
	var buf strings.Builder
	for resp := range responses {
		if resp.Error != nil {
			return false, fmt.Errorf("judge: %s", resp.Error.Message)
		}
		if len(resp.Choices) > 0 {
			buf.WriteString(resp.Choices[0].Message.Content)
		}
	}
	if strings.TrimSpace(buf.String()) == "" {
		return false, fmt.Errorf("empty judge response")
	}
	return strings.Contains(strings.ToLower(buf.String()), "yes"), nil
}

func (mr *LMEModeResult) judgeLabel() string {
	if mr.JudgeError != "" {
		return "error"
	}
	if mr.Correct == nil {
		return "ungraded"
	}
	if *mr.Correct {
		return "yes"
	}
	return "no"
}

// lmeJudgePrompt returns the official LongMemEval QA judge prompt.
func lmeJudgePrompt(
	task, question, answer, response string,
	abstention bool,
) (string, error) {
	if abstention {
		template := "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: %s\n\nExplanation: %s\n\nModel Response: %s\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
		return fmt.Sprintf(template, question, answer, response), nil
	}
	switch task {
	case "single-session-user", "single-session-assistant", "multi-session":
		template := "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: %s\n\nCorrect Answer: %s\n\nModel Response: %s\n\nIs the model response correct? Answer yes or no only."
		return fmt.Sprintf(template, question, answer, response), nil
	case "temporal-reasoning":
		template := "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: %s\n\nCorrect Answer: %s\n\nModel Response: %s\n\nIs the model response correct? Answer yes or no only."
		return fmt.Sprintf(template, question, answer, response), nil
	case "knowledge-update":
		template := "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: %s\n\nCorrect Answer: %s\n\nModel Response: %s\n\nIs the model response correct? Answer yes or no only."
		return fmt.Sprintf(template, question, answer, response), nil
	case "single-session-preference":
		template := "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: %s\n\nRubric: %s\n\nModel Response: %s\n\nIs the model response correct? Answer yes or no only."
		return fmt.Sprintf(template, question, answer, response), nil
	default:
		return "", fmt.Errorf("unsupported LongMemEval question type %q", task)
	}
}
