import { BrowserRouter } from 'react-router-dom'
import { ThemeProvider } from './theme'
import { AppRouter } from './router'

export function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <AppRouter />
      </BrowserRouter>
    </ThemeProvider>
  )
}
