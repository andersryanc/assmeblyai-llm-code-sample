package dialog

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/rs/zerolog"
)

type AssemblyAIV3 struct {
	callID             string
	ws                 *websocket.Conn
	sessionID          string
	connected          bool
	connectedMutex     sync.Mutex
	handleTranscript   func(text string)
	logger             zerolog.Logger
	silenceThresholdMs int64
	ctx                context.Context
	cancel             context.CancelFunc
	wg                 sync.WaitGroup
}

func NewAssemblyAIV3Transcriber(ctx context.Context, logger zerolog.Logger, callID string, silenceThresholdMs int64, handleTranscript func(text string)) (*AssemblyAIV3, error) {
	// Create a context that can be cancelled independently but respects the parent context
	transcribeCtx, cancel := context.WithCancel(ctx)

	a := &AssemblyAIV3{
		callID:             callID,
		handleTranscript:   handleTranscript,
		logger:             logger,
		silenceThresholdMs: silenceThresholdMs,
		ctx:                transcribeCtx,
		cancel:             cancel,
	}

	err := a.connect()
	if err != nil {
		cancel()
		return nil, err
	}

	return a, nil
}

func (a *AssemblyAIV3) connect() error {
	a.connectedMutex.Lock()
	defer a.connectedMutex.Unlock()

	if a.connected {
		return nil
	}

	headers := http.Header{
		"Authorization": []string{os.Getenv("ASSEMBLYAI_API_KEY")},
	}

	ws, _, err := websocket.DefaultDialer.Dial("wss://streaming.assemblyai.com/v3/ws?sample_rate=8000&encoding=pcm_mulaw&format_turns=true&call_id="+a.callID, headers)
	if err != nil {
		return fmt.Errorf("failed to dial websocket: %w", err)
	}
	a.ws = ws

	// a.logger.Info().Str("previousAssemblyaiSessionId", a.sessionID).
	// 	Msg("assemblyai_v3.connect: connected successfully")

	a.wg.Add(1)
	go a.readMessages()

	a.connected = true

	return nil
}

func (a *AssemblyAIV3) readMessages() {
	defer func() {
		a.wg.Done()
		// a.logger.Info().
		// 	Str("assemblyaiSessionId", a.sessionID).
		// 	Msg("assemblyai_v3.readMessages: ended")
	}()

	for {
		select {
		case <-a.ctx.Done():
			a.logger.Debug().
				Str("assemblyaiSessionId", a.sessionID).
				Msg("assemblyai_v3.readMessages: context cancelled")
			return
		default:
		}

		var message map[string]any
		err := a.ws.ReadJSON(&message)
		if err != nil {
			// Check if this is due to context cancellation or normal close
			select {
			case <-a.ctx.Done():
				a.logger.Debug().
					Str("assemblyaiSessionId", a.sessionID).
					Msg("assemblyai_v3.readMessages: stopped due to context cancellation")
				return
			default:
			}

			a.logger.Error().Err(err).Caller().
				Str("assemblyaiSessionId", a.sessionID).
				Msg("assemblyai_v3.readMessages: failed to read json from ws")
			return
		}

		switch message["type"] {
		case "Begin":
			a.sessionID, _ = message["id"].(string)
			expiresAt, _ := message["expires_at"].(float64)

			a.logger.Debug().Str("assemblyaiSessionId", a.sessionID).
				Float64("expiredAt", expiresAt).
				Float64("expiresInMinutes", time.Until(time.Unix(int64(expiresAt), 0)).Minutes()).
				Msg("assemblyai_v3.Begin")

		case "Turn":
			// a.logger.Debug().Str("assemblyaiSessionId", a.sessionID).
			// 	Any("data", message).
			// 	Msg("assemblyai.Turn")

			text, _ := message["transcript"].(string)
			final, _ := message["end_of_turn"].(bool)
			formatted, _ := message["turn_is_formatted"].(bool)

			if final && formatted {
				a.logger.Debug().Str("assemblyaiSessionId", a.sessionID).
					Str("text", text).
					Bool("final", final).
					Bool("formatted", formatted).
					Msg("assemblyai_v3.Turn")

				// Check if context is still valid before calling handler
				select {
				case <-a.ctx.Done():
					return
				default:
					a.handleTranscript(text)
				}
			}

		default:
			a.logger.Info().Str("assemblyaiSessionId", a.sessionID).
				Any("data", message).
				Msg("assemblyai_v3.Unknown")
		}
	}
}

// type terminatePayload struct {
// 	Type string `json:"type"`
// }

func (a *AssemblyAIV3) Disconnect(ctx context.Context) error {
	a.connectedMutex.Lock()
	defer a.connectedMutex.Unlock()

	if !a.connected {
		// a.logger.Info().Str("assemblyaiSessionId", a.sessionID).
		// 	Msg("assemblyai_v3.Disconnect: not connected")
		return nil
	}

	a.connected = false

	// Cancel the context to signal readMessages to stop
	a.cancel()

	// payload := terminatePayload{
	// 	Type: "Terminate",
	// }
	// err := a.ws.WriteJSON(payload)
	// if err != nil {
	// 	return err
	// }

	// Close the websocket connection
	if a.ws != nil {
		err := a.ws.Close()
		if err != nil {
			a.logger.Error().Err(err).
				Str("assemblyaiSessionId", a.sessionID).
				Msg("assemblyai_v3.Disconnect: failed to close websocket")
		}
		a.ws = nil
	}

	// Wait for readMessages goroutine to finish with timeout
	doneCh := make(chan struct{})
	go func() {
		a.wg.Wait()
		close(doneCh)
	}()

	select {
	case <-doneCh:
		// a.logger.Info().Str("assemblyaiSessionId", a.sessionID).
		// 	Msg("assemblyai_v3.Disconnect: readMessages goroutine finished gracefully")
	case <-time.After(5 * time.Second):
		a.logger.Warn().Str("assemblyaiSessionId", a.sessionID).
			Msg("assemblyai_v3.Disconnect: timeout waiting for readMessages goroutine to finish")
	}

	// a.logger.Info().Str("assemblyaiSessionId", a.sessionID).
	// 	Msg("assemblyai_v3.Disconnect: disconnected successfully")

	return nil
}

func (a *AssemblyAIV3) Reconnect(ctx context.Context) error {
	if err := a.Disconnect(ctx); err != nil {
		return fmt.Errorf("failed to disconnect: %w", err)
	}

	// Create new context for the reconnection
	a.ctx, a.cancel = context.WithCancel(context.Background())

	if err := a.connect(); err != nil {
		a.cancel()
		return fmt.Errorf("failed to connect: %w", err)
	}

	return nil
}

func (a *AssemblyAIV3) Send(ctx context.Context, sample []byte) error {
	a.connectedMutex.Lock()
	defer a.connectedMutex.Unlock()

	if !a.connected {
		// a.logger.Warn().Str("assemblyaiSessionId", a.sessionID).
		// 	Msg("assemblyai_v3.Send: not connected")
		return nil
	}
	if a.ws == nil {
		// a.logger.Warn().Str("assemblyaiSessionId", a.sessionID).
		// 	Msg("assemblyai_v3.Send: ws is nil")
		return nil
	}

	// Check if context is cancelled
	select {
	case <-a.ctx.Done():
		return fmt.Errorf("context cancelled")
	default:
	}

	if err := a.ws.WriteMessage(websocket.BinaryMessage, sample); err != nil {
		a.logger.Error().Err(err).Caller().
			Str("assemblyaiSessionId", a.sessionID).
			Msg("assemblyai_v3.Send: failed to write message")
		return fmt.Errorf("failed to write message: %w", err)
	}

	return nil
}
