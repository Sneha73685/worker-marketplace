import { BrowserRouter } from 'react-router-dom'
import { ThemeProvider } from './theme'
import { StageContextProvider } from '../state/StageContext'
import { AppRouter } from './router'

export function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <StageContextProvider>
          <AppRouter />
        </StageContextProvider>
      </BrowserRouter>
    </ThemeProvider>
  )
}
