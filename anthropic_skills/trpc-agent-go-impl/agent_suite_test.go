//
// Tencent is pleased to support the open source community by making
// trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/runner"
	skillrepo "trpc.group/trpc-go/trpc-agent-go/skill"
)

func TestAccumulateUsage_DedupByResponseID(t *testing.T) {
	totals := usageTotals{}
	seen := make(map[string]struct{})
	resp := &model.Response{
		ID: "r1",
		Usage: &model.Usage{
			PromptTokens:     1,
			CompletionTokens: 2,
			TotalTokens:      3,
		},
	}

	accumulateUsage(&totals, resp, seen)
	accumulateUsage(&totals, resp, seen)

	require.Equal(t, 1, totals.Steps)
	require.Equal(t, 1, totals.PromptTokens)
	require.Equal(t, 2, totals.CompletionTokens)
	require.Equal(t, 3, totals.TotalTokens)
}

func TestAccumulateUsage_EmptyIDCountsEveryTime(t *testing.T) {
	totals := usageTotals{}
	seen := make(map[string]struct{})
	resp := &model.Response{
		Usage: &model.Usage{
			PromptTokens:     1,
			CompletionTokens: 1,
			TotalTokens:      2,
		},
	}

	accumulateUsage(&totals, resp, seen)
	accumulateUsage(&totals, resp, seen)

	require.Equal(t, 2, totals.Steps)
	require.Equal(t, 2, totals.PromptTokens)
	require.Equal(t, 2, totals.CompletionTokens)
	require.Equal(t, 4, totals.TotalTokens)
}

func TestIsSkillExecCallWorkspaceExecByCommandPath(t *testing.T) {
	call := toolCall{
		Name: toolWorkspaceExec,
		Args: json.RawMessage(
			`{"command":"grep -E '^[[:space:]]*#' ` +
				`skills/academy-guide/SKILL.md | head -n 1"}`,
		),
	}

	require.True(t, isSkillExecCall(call, "academy-guide"))
	require.False(t, isSkillExecCall(call, "academy-guide-extra"))
	require.False(t, isSkillExecCall(call, "pdf"))
}

func TestSkillExecToolPrefersSkillRun(t *testing.T) {
	calls := []toolCall{
		{
			Name: toolWorkspaceExec,
			Args: json.RawMessage(
				`{"command":"cat skills/academy-guide/SKILL.md"}`,
			),
		},
		{
			Name: toolSkillRun,
			Args: json.RawMessage(
				`{"skill":"academy-guide","command":"cat SKILL.md"}`,
			),
		},
	}

	require.Equal(t, toolSkillRun, skillExecTool(calls, "academy-guide"))
	require.Equal(
		t,
		toolWorkspaceExec,
		skillExecTool(calls[:1], "academy-guide"),
	)
}

func TestAgentCasesFinishBeforeReturningFailure(t *testing.T) {
	for _, tc := range []struct {
		name    string
		failAt  map[int]bool
		errorAt map[int]bool
	}{
		{"all pass", nil, nil},
		{"doc extra and composed failures", map[int]bool{10: true, 20: true, 21: true, 23: true}, nil},
		{"last case fails", map[int]bool{24: true}, nil},
		{"quality and execution failures", map[int]bool{1: true}, map[int]bool{2: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			yes, no := true, false
			var expected []agentCaseResult
			for i := 1; i <= 20; i++ {
				expected = append(expected, agentCaseResult{Group: "doc", Name: fmt.Sprintf("skill-%02d", i), Passed: &yes})
			}
			expected = append(expected, agentCaseResult{Group: "extra", Name: skillInternalComms, Passed: &yes})
			for _, name := range []string{scenarioBrandLanding, scenarioLaunchKit, scenarioDocxToPPTX, scenarioTemplateToValidate} {
				expected = append(expected, agentCaseResult{Group: "composed", Name: name, Passed: &yes})
			}
			var cases []agentCase
			var visited []int
			var causes []error
			for i, row := range expected {
				i := i
				var cause error
				if tc.failAt[i] {
					cause = errors.New(row.Name)
					cause = mismatchf("wrong result: %w", cause)
					if len(tc.errorAt) == 0 {
						causes = append(causes, cause)
					}
					expected[i].Passed = &no
					expected[i].FailureType = "assertion_failure"
					expected[i].Reason = "wrong result: " + row.Name
				} else if tc.errorAt[i] {
					cause = errors.New("model unavailable")
					causes = append(causes, cause)
					expected[i].Passed = nil
					expected[i].FailureType = "execution_error"
					expected[i].Reason = "model unavailable"
				}
				cases = append(cases, agentCase{row.Group, row.Name, func(*agentCaseResult) error {
					visited = append(visited, i)
					return cause
				}})
			}
			err := runAgentCases(cases, root, false)
			require.Equal(t, len(causes) == 0, err == nil)
			var quality *suiteQualityFailure
			require.Equal(t, len(tc.failAt) > 0 && len(tc.errorAt) == 0, errors.As(err, &quality))
			for _, cause := range causes {
				require.ErrorIs(t, err, cause)
			}
			require.Len(t, visited, len(expected))
			for i, v := range visited {
				require.Equal(t, i, v)
			}
			raw, err := os.ReadFile(filepath.Join(root, "agent-cases.json"))
			require.NoError(t, err)
			var results []agentCaseResult
			require.NoError(t, json.Unmarshal(raw, &results))
			require.Equal(t, expected, results)
		})
	}
}

type workspaceTestModel struct{}

func (workspaceTestModel) Info() model.Info { return model.Info{Name: "workspace-test"} }
func (workspaceTestModel) GenerateContent(_ context.Context, req *model.Request) (<-chan *model.Response, error) {
	msg := model.Message{Role: model.RoleAssistant, Content: "done"}
	last := req.Messages[len(req.Messages)-1]
	var call model.ToolCall
	if last.Role != model.RoleTool {
		call = model.ToolCall{ID: "load", Type: "function", Function: model.FunctionDefinitionParam{
			Name: "skill_load", Arguments: []byte(`{"skill":"fixture"}`),
		}}
	} else if last.ToolID == "load" {
		name := "skill_run"
		if _, ok := req.Tools["workspace_exec"]; ok {
			name = "workspace_exec"
		}
		call = model.ToolCall{ID: "execute", Type: "function", Function: model.FunctionDefinitionParam{
			Name: name, Arguments: []byte(`{"skill":"fixture","command":"echo marker > \"$WORKSPACE_DIR/out/result\"" }`),
		}}
	}
	if call.ID != "" {
		msg.Content = ""
		msg.ToolCalls = []model.ToolCall{call}
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{Done: true, Choices: []model.Choice{{Message: msg}}}
	close(ch)
	return ch, nil
}

func TestRunnerVerifiesFileInReturnedWorkspace(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(root, "fixture"), 0755))
	require.NoError(t, os.WriteFile(filepath.Join(root, "fixture", "SKILL.md"), []byte("---\nname: fixture\ndescription: test fixture\n---\n# fixture"), 0644))
	repo, err := skillrepo.NewFSRepository(root)
	require.NoError(t, err)
	ex := newObservedExecutor(t.TempDir())
	a := llmagent.New("tester", llmagent.WithModel(workspaceTestModel{}), llmagent.WithSkills(repo), llmagent.WithCodeExecutor(ex), llmagent.WithMaxToolIterations(3))
	r := runner.NewRunner("workspace-test", a)
	defer r.Close()
	cap, err := runOnce(r, "bench", "scenario-launch_kit_deck", model.NewUserMessage("run fixture"), false, false)
	require.NoError(t, err)
	dir, err := cap.workspace.directory()
	require.NoError(t, err)
	// The local executor installs a read-only skill tree.
	t.Cleanup(func() { _ = os.Chmod(filepath.Join(dir, "skills", "fixture"), 0755) })
	data, err := os.ReadFile(filepath.Join(dir, "out", "result"))
	require.NoError(t, err)
	require.Equal(t, "marker\n", string(data))
}

func TestFailureReasonOmitsDebugPayload(t *testing.T) {
	require.Equal(t, "missing skill execution", shortFailureReason(errors.New("missing skill execution tool_calls=skill_load answer=debug")))
	var missing runWorkspace
	_, err := missing.directory()
	require.Error(t, err)
	var mismatch *caseMismatch
	require.False(t, errors.As(err, &mismatch))
}

func TestAgentCaseArtifactRedactsCredentials(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "fake-shared-key")
	t.Setenv("MODEL_GATEWAY_ROUTING_KEY", "fake-shared-key-routing")
	t.Setenv("OPENAI_EMBEDDING_API_KEY", "fake-embedding-key")
	tests := []struct{ message, want string }{
		{"pdf: HTTP 401 for fake-shared-key-routing and fake-shared-key", "pdf: HTTP 401 for [redacted] and [redacted]"},
		{"embedding failed with fake-embedding-key", "embedding failed with [redacted]"},
		{"pdf: HTTP 403 Authorization: Bearer fake-header-secret", "pdf: HTTP 403 Authorization: [redacted]"},
		{"proxy failed: proxy-authorization: Basic fake-basic", "proxy failed: proxy-authorization: [redacted]"},
		{`HTTP 401 headers={"x-API-key":"fake-json-key"}`, `HTTP 401 headers={"x-API-key": [redacted]`},
		{"tool failed: map[X-Smg-Routing-Key:[fake-first fake-second]]", "tool failed: map[X-Smg-Routing-Key: [redacted]"},
		{"missing skill execution pdf", "missing skill execution pdf"},
		{strings.Repeat("a", 235) + "fake-shared-key-routing", strings.Repeat("a", 235) + "[red…"},
	}
	var cases []agentCase
	for i, tc := range tests {
		err := errors.New(tc.message)
		cases = append(cases, agentCase{"doc", fmt.Sprint(i), func(*agentCaseResult) error { return err }})
	}
	root := t.TempDir()
	require.Error(t, runAgentCases(cases, root, false))
	data, err := os.ReadFile(filepath.Join(root, "agent-cases.json"))
	require.NoError(t, err)
	require.NotContains(t, string(data), "fake-")
	var rows []agentCaseResult
	require.NoError(t, json.Unmarshal(data, &rows))
	require.Len(t, rows, len(tests))
	for i, row := range rows {
		require.Equal(t, tests[i].want, row.Reason)
		require.Equal(t, "execution_error", row.FailureType)
		require.Nil(t, row.Passed)
	}
}

func TestAgentFailureLogsAndErrorsRedactCredentials(t *testing.T) {
	const key = "fake-configured-key"
	t.Setenv("MODEL_GATEWAY_ROUTING_KEY", key)
	root := t.TempDir()
	log, err := os.CreateTemp(root, "progress-*")
	require.NoError(t, err)
	stderr := os.Stderr
	os.Stderr = log
	t.Cleanup(func() { os.Stderr = stderr; _ = log.Close() })

	// Both normal and debug progress may include live tool output.
	for _, debug := range []bool{false, true} {
		pr := newAgentPrinter(true, debug)
		pr.event(&event.Event{Response: &model.Response{Error: &model.ResponseError{
			Message: "HTTP 403 Authorization: Bearer fake-header\n fake-continuation",
		}}})
		pr.message(model.Message{Role: model.RoleTool, Content: `{"X-Api-Key":["fake-tool-value"]}`})
		pr.printBlock("", "preview "+key, len("preview fake-configured"))
	}

	cause := errors.New("HTTP 401 " + key + " Authorization: Bearer fake-case-header")
	for _, caseErr := range []error{cause, mismatchf("assertion: %w", cause)} {
		err := runAgentCases([]agentCase{{"doc", "pdf", func(*agentCaseResult) error { return caseErr }}}, root, true)
		require.ErrorIs(t, err, cause)
		var quality *suiteQualityFailure
		require.Equal(t, caseErr != cause, errors.As(err, &quality))
		require.Contains(t, err.Error(), "doc/pdf:")
		require.Contains(t, err.Error(), "HTTP 401 [redacted] Authorization: [redacted]")
		require.NotContains(t, err.Error(), "fake-")
	}

	data, err := os.ReadFile(log.Name())
	require.NoError(t, err)
	output := string(data)
	require.NotContains(t, output, "fake-")
	require.Contains(t, output, "event error: HTTP 403 Authorization: [redacted]")
	require.Contains(t, output, "preview [redacted]")
	require.Contains(t, output, "doc/pdf: HTTP 401 [redacted] Authorization: [redacted]")
}

func TestComposedArtifactAndSkillChecks(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(root, skillBrandGuide), 0755))
	require.NoError(t, os.WriteFile(filepath.Join(root, skillBrandGuide, skillDefinitionFile), []byte(testBrandSkillMD()), 0644))
	repo, err := skillrepo.NewFSRepository(root)
	require.NoError(t, err)
	tasks := composedTasks(repo)
	require.Len(t, tasks, 4)
	brand := tasks[0]
	require.Equal(t, scenarioBrandLanding, brand.name)

	// Like build #3: both skills loaded, the frontend wrote directly to out/.
	ws := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(ws, dirBrandLanding), 0755))
	for name, content := range map[string]string{
		fileBrandTokens: testBrandTokensJSON(), fileBrandStylesCSS: testBrandStylesCSS(), fileBrandIndexHTML: testBrandIndexHTML(),
	} {
		require.NoError(t, os.WriteFile(filepath.Join(ws, name), []byte(content), 0644))
	}
	cap := runCapture{
		workspace: &runWorkspace{path: ws},
		ToolCalls: []toolCall{
			{"a", toolSkillLoad, []byte(`{"skill":"brand-guidelines"}`)},
			{"b", toolWorkspaceExec, []byte(`{"command":"cat SKILL.md","cwd":"skills/brand-guidelines"}`)},
			{"c", toolSkillLoad, []byte(`{"skill":"frontend-design"}`)},
			{"d", toolWorkspaceExec, []byte(`{"command":"echo html > out/brand_landing/index.html"}`)},
		},
		ToolResults: []toolResult{
			{"a", toolSkillLoad, `"loaded: brand-guidelines"`},
			{"b", toolWorkspaceExec, `{"exit_code":0,"status":"exited"}`},
			{"c", toolSkillLoad, `"loaded: frontend-design"`},
			{"d", toolWorkspaceExec, `{"exit_code":0,"status":"exited"}`},
		},
	}
	run := func() (agentCaseResult, error) {
		t.Helper()
		err := runAgentCases([]agentCase{{"composed", brand.name, func(r *agentCaseResult) error {
			return brand.evaluate(cap, r)
		}}}, root, false)
		raw, readErr := os.ReadFile(filepath.Join(root, "agent-cases.json"))
		require.NoError(t, readErr)
		var rows []agentCaseResult
		require.NoError(t, json.Unmarshal(raw, &rows))
		require.Len(t, rows, 1)
		return rows[0], err
	}
	row, err := run()
	require.NoError(t, err)
	require.True(t, *row.Passed)
	require.True(t, *row.ArtifactPassed)
	require.Equal(t, []string{skillBrandGuide, skillFrontendDesign}, row.LoadedSkills)
	require.Equal(t, []string{skillBrandGuide}, row.MatchedExecutionSkills)
	require.Error(t, requireSuccessfulSkillRun(cap, skillFrontendDesign, false))

	// A failure on the first command cannot borrow an unrelated success.
	cap.ToolResults[1].ToolID = "unrelated"
	cap.ToolResults[2].Content = `"unknown skill"`
	row, err = run()
	require.NoError(t, err)
	require.Empty(t, row.MatchedExecutionSkills)
	require.Equal(t, []string{skillBrandGuide}, row.LoadedSkills)

	// Even full execution coverage cannot rescue a missing deliverable.
	cap.ToolResults[1].ToolID = "b"
	cap.ToolCalls[3].Args = []byte(`{"command":"cat skills/frontend-design/SKILL.md"}`)
	require.NoError(t, os.Remove(filepath.Join(ws, fileBrandIndexHTML)))
	row, err = run()
	var quality *suiteQualityFailure
	require.ErrorAs(t, err, &quality)
	require.False(t, *row.Passed)
	require.False(t, *row.ArtifactPassed)
	require.Equal(t, row.ExpectedSkills, row.MatchedExecutionSkills)
	require.Equal(t, "assertion_failure", row.FailureType)

	cap.workspace = &runWorkspace{}
	row, err = run()
	require.Error(t, err)
	require.Nil(t, row.Passed)
	require.Nil(t, row.ArtifactPassed)
	require.Equal(t, "execution_error", row.FailureType)

	// A turn ending after load alone is a graded failure, not an executor error.
	cap.ToolCalls = cap.ToolCalls[:1]
	cap.ToolResults = cap.ToolResults[:1]
	row, err = run()
	require.ErrorAs(t, err, &quality)
	require.False(t, *row.ArtifactPassed)
	require.Equal(t, "no output files produced", row.Reason)
}

func TestComposedChecksEverySkill(t *testing.T) {
	task := composedTasks(nil)[2]
	require.Equal(t, scenarioDocxToPPTX, task.name)
	cap := runCapture{
		workspace: &runWorkspace{path: t.TempDir()},
		ToolCalls: []toolCall{
			{"x", toolWorkspaceExec, []byte(`{"command":"cat skills/docx/SKILL.md"}`)},
			{"y", toolWorkspaceExec, []byte(`{"command":"unzip out/docx_bench.docx"}`)},
			{"z", toolWorkspaceExec, []byte(`{"command":"cat skills/pptx/SKILL.md"}`)},
		},
		ToolResults: []toolResult{
			{"x", toolWorkspaceExec, `{"exit_code":1}`},
			{"y", toolWorkspaceExec, `{"exit_code":0}`},
			{"z", toolWorkspaceExec, `{"status":"timed_out"}`},
		},
	}
	var result agentCaseResult
	err := task.evaluate(cap, &result)
	require.ErrorIs(t, err, os.ErrNotExist)
	require.Equal(t, []string{skillDocx, skillPPTX}, result.ExpectedSkills)
	require.Empty(t, result.LoadedSkills)
	require.Empty(t, result.MatchedExecutionSkills)
}

func TestPromptsUseAvailableExecutionTool(t *testing.T) {
	for _, prompt := range []string{docCasePrompt(skillDocx), internalCommsPrompt(), brandLandingPrompt()} {
		require.NotContains(t, prompt, "skill_run")
		require.Contains(t, prompt, "workspace_exec")
	}
}

func TestAgentCaseCaptureJoinsCallsByIDAndRedacts(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "private-value")
	var got agentCaseResult
	got.capture("inspect", runCapture{
		AnswerText: "done", ToolCalls: []toolCall{{ID: "a", Name: "skill_load"}, {ID: "b", Name: "skill_run", Args: []byte("private-value")}},
		ToolResults: []toolResult{{ToolID: "b", Content: "private-value"}, {ToolID: "a", Content: "loaded"}},
	})
	require.Len(t, got.Steps, 2)
	require.Equal(t, "loaded", got.Steps[0].Result)
	require.NotContains(t, got.Steps[1].Arguments, "private-value")
	require.NotContains(t, got.Steps[1].Result, "private-value")
}
