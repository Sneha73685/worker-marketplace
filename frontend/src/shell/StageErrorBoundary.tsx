import { Component } from 'react'
import type { ReactNode } from 'react'
import { ErrorState } from '../ui/StateViews'

interface State {
  error: Error | null
  resetKey: string
}

/**
 * Last line of defense: an unexpected rendering error degrades this one
 * stage to a recoverable message — the rail, theme and other stages keep
 * working. Data failures never reach here (they are Resource errors).
 */
export class StageErrorBoundary extends Component<{ children: ReactNode; resetKey: string }, State> {
  state: State = { error: null, resetKey: this.props.resetKey }

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error }
  }

  // Navigating to another stage clears a previous stage's error.
  static getDerivedStateFromProps(props: { resetKey: string }, state: State): Partial<State> | null {
    return props.resetKey !== state.resetKey ? { error: null, resetKey: props.resetKey } : null
  }

  render() {
    if (this.state.error) {
      return (
        <div style={{ padding: 'var(--space-5)' }}>
          <ErrorState title="This stage failed to render." message={this.state.error.message} onRetry={() => this.setState({ error: null })} />
        </div>
      )
    }
    return this.props.children
  }
}
