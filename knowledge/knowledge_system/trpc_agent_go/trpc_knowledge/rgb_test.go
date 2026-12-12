package main

import (
	"encoding/json"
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
