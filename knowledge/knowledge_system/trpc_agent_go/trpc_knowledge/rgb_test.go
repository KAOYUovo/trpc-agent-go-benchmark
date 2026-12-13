package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestControlledRGBUsesOnlyProvidedPassages(t *testing.T) {
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil || !strings.Contains(string(body), rgbInstruction) ||
			!strings.Contains(string(body), "passage A") || strings.Contains(string(body), "knowledge_search") {
			t.Errorf("unexpected RGB request: %s, %v", body, err)
		}
		var req struct{ Tools []json.RawMessage }
		if err := json.Unmarshal(body, &req); err != nil || len(req.Tools) != 0 {
			t.Errorf("controlled prompt must not offer retrieval: %s", body)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"A"},"finish_reason":"stop"}]}`)
	}))
	defer api.Close()
	t.Setenv("OPENAI_BASE_URL", api.URL+"/v1")
	t.Setenv("OPENAI_API_KEY", "test")
	old := knowledgeSvc
	defer func() { knowledgeSvc = old }()
	svc, err := NewKnowledgeServiceWithConfig(&ServiceConfig{StoreType: VectorStoreInMemory, ModelName: "test"})
	if err != nil {
		t.Fatal(err)
	}
	knowledgeSvc = svc
	r := httptest.NewRequest(http.MethodPost, "/answer", strings.NewReader(`{"question":"passage A","rgb_controlled":true}`))
	w := httptest.NewRecorder()
	handleAnswer(w, r)
	var got AnswerResponse
	if w.Code != http.StatusOK || json.Unmarshal(w.Body.Bytes(), &got) != nil || got.Answer != "A" {
		t.Fatalf("response %d: %s", w.Code, w.Body)
	}
}

func TestRGBErrorType(t *testing.T) {
	for msg, want := range map[string]string{
		"gateway: 429 Too Many Requests":          "rate_limited",
		"context deadline exceeded":               "upstream_timeout",
		"request failed: context_length_exceeded": "context_limit",
		"unknown": "agent_execution_error",
	} {
		if got := rgbErrorType(errors.New(msg + " Authorization: secret")); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
}

func TestControlledErrorOmitsGatewayDetails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"context_length_exceeded: sensitive gateway details","type":"invalid_request_error","code":"context_length_exceeded"}}`)
	}))
	defer server.Close()
	t.Setenv("OPENAI_BASE_URL", server.URL+"/v1")
	t.Setenv("OPENAI_API_KEY", "local-test")
	old := knowledgeSvc
	defer func() { knowledgeSvc = old }()
	svc, err := NewKnowledgeService(VectorStoreInMemory, "test", 0)
	if err != nil {
		t.Fatal(err)
	}
	knowledgeSvc = svc
	r := httptest.NewRequest(http.MethodPost, "/answer", strings.NewReader(`{"question":"passage A","rgb_controlled":true}`))
	w := httptest.NewRecorder()
	handleAnswer(w, r)
	var got AnswerErrorResponse
	if w.Code != http.StatusInternalServerError || json.Unmarshal(w.Body.Bytes(), &got) != nil || got.ErrorType != "context_limit" || strings.Contains(w.Body.String(), "sensitive") {
		t.Fatalf("response %d: %s", w.Code, w.Body)
	}
}
